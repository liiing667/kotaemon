"""MCP Tool for kotaemon agents.

Bridges the MCP SDK's tool schema with kotaemon's BaseTool abstraction
so MCP tools can be seamlessly used by ReAct/ReWOO agents.

This module contains:
- MCPTool: BaseTool wrapper for individual MCP server tools
- Tool discovery/creation functions for building MCPTool instances from config
- Config parsing utilities
"""

import asyncio
import json
import logging
import shlex
import threading
from typing import Any, Optional, Type, Union

from pydantic import BaseModel, Field, ValidationError, create_model

from .base import BaseTool, ToolException

logger = logging.getLogger(__name__)


class MCPToolValidationError(Exception):
    """Raised when tool arguments fail schema validation.

    Raising this error *before* any MCP server connection is opened guarantees
    that invalid arguments never produce a side effect on the tool service.
    """


# ---------------------------------------------------------------------------
# JSON Schema → Pydantic helpers
# ---------------------------------------------------------------------------


def _json_schema_type_to_python(json_type: str) -> type:
    """Map JSON Schema types to Python types."""
    mapping: dict[str, type] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    return mapping.get(json_type, str)


def _json_schema_to_python_type(prop_info: dict) -> Any:
    """Recursively convert a JSON Schema property into a Python annotation.

 Supports:
    - primitive types (string, integer, number, boolean, object, array)
    - nullable types via ``"type": ["string", "null"]`` or ``"nullable": true``
    - nested ``object`` properties with their own ``properties`` block
    - ``array`` types, honouring ``items`` (including nested object arrays)
    - composition keywords ``anyOf`` / ``oneOf`` / ``allOf``
    """
    # Composition: anyOf / oneOf -> union of the sub-schemas; allOf -> first
    for keyword in ("anyOf", "oneOf"):
        composition_schemas = prop_info.get(keyword)
        if composition_schemas:
            sub_types = [
                _json_schema_to_python_type(sub)
                for sub in composition_schemas
                if sub.get("type") != "null"
            ]
            has_null = any(
                sub.get("type") == "null" for sub in composition_schemas
            )
            if not sub_types:
                annotation: Any = dict
            elif len(sub_types) == 1:
                annotation = sub_types[0]
            else:
                annotation = Union[tuple(sub_types)]  # type: ignore[valid-type]
            if has_null:
                annotation = Optional[annotation]
            return annotation

    if "allOf" in prop_info and prop_info["allOf"]:
        return _json_schema_to_python_type(prop_info["allOf"][0])

    json_type = prop_info.get("type", "string")

    # Nullable expressed as a list of types, e.g. {"type": ["string", "null"]}
    if isinstance(json_type, list):
        non_null = [t for t in json_type if t != "null"]
        is_nullable = "null" in json_type
        base = (
            _json_schema_type_to_python(non_null[0])
            if non_null
            else _json_schema_type_to_python("string")
        )
        return Optional[base] if is_nullable else base

    if json_type == "object":
        nested_properties = prop_info.get("properties")
        if nested_properties:
            nested_required = set(prop_info.get("required", []))
            nested_fields: dict[str, Any] = {}
            for nested_name, nested_info in nested_properties.items():
                nested_type = _json_schema_to_python_type(nested_info)
                nested_desc = nested_info.get("description", "")
                if nested_name in nested_required:
                    nested_fields[nested_name] = (
                        nested_type,
                        Field(..., description=nested_desc),
                    )
                else:
                    nested_fields[nested_name] = (
                        Optional[nested_type],
                        Field(
                            default=nested_info.get("default", None),
                            description=nested_desc,
                        ),
                    )
            return create_model(
                f"MCPNested_{id(prop_info)}", **nested_fields
            )
        return dict

    if json_type == "array":
        item_info = prop_info.get("items")
        if item_info:
            item_type = _json_schema_to_python_type(item_info)
            return list[item_type]  # type: ignore[valid-type]
        return list

    base_type = _json_schema_type_to_python(json_type)
    if prop_info.get("nullable"):
        return Optional[base_type]
    return base_type


def build_args_model(tool_name: str, input_schema: dict) -> Type[BaseModel]:
    """Build a Pydantic model from MCP tool's JSON Schema input_schema."""
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    fields: dict[str, Any] = {}
    for prop_name, prop_info in properties.items():
        python_type = _json_schema_to_python_type(prop_info)
        description = prop_info.get("description", "")
        if prop_name in required:
            fields[prop_name] = (python_type, Field(..., description=description))
        else:
            default = prop_info.get("default", None)
            fields[prop_name] = (
                Optional[python_type],
                Field(default=default, description=description),
            )

    model_name = f"MCPArgs_{tool_name}"
    return create_model(model_name, **fields)


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


def parse_mcp_config(config: dict) -> dict:
    """Parse a JSON config into normalised transport/command/args/env.

    Handles the case where the user puts the full command string
    (e.g. ``"npx -y mcp-remote https://..."`` ) into the command field.

    Returns a dict with keys: transport, command, args, env.
    """
    transport = config.get("transport", "stdio")
    command = config.get("command", "")
    args = config.get("args", [])
    env = config.get("env", {})
    url = config.get("url", "")

    # If stdio and args is empty but command has spaces, split it
    if transport == "stdio" and not args and " " in command:
        parts = shlex.split(command)
        command = parts[0]
        args = parts[1:]

    return {
        "transport": transport,
        "command": command if transport == "stdio" else url,
        "args": args,
        "env": env,
    }


# ---------------------------------------------------------------------------
# Tool discovery & creation
# ---------------------------------------------------------------------------


def _make_tool(parsed: dict, tool_info: Any) -> "MCPTool":
    """Build an MCPTool from MCP tool info."""
    input_schema = tool_info.inputSchema if hasattr(tool_info, "inputSchema") else {}
    args_model = (
        build_args_model(tool_info.name, input_schema) if input_schema else None
    )

    return MCPTool(
        name=tool_info.name,
        description=tool_info.description or f"MCP tool: {tool_info.name}",
        args_schema=args_model,
        server_transport=parsed["transport"],
        server_command=parsed["command"],
        server_args=parsed.get("args", []),
        server_env=parsed.get("env", {}),
        mcp_tool_name=tool_info.name,
    )


async def _async_discover_tools(parsed: dict) -> list["MCPTool"]:
    """Async: connect to an MCP server and return MCPTool wrappers."""
    from mcp import ClientSession
    from mcp.client.sse import sse_client
    from mcp.client.stdio import StdioServerParameters, stdio_client

    tools: list[MCPTool] = []
    transport = parsed["transport"]

    if transport == "stdio":
        server_params = StdioServerParameters(
            command=parsed["command"],
            args=parsed.get("args", []),
            env=parsed.get("env") or None,
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                for tool_info in result.tools:
                    tools.append(_make_tool(parsed, tool_info))
    elif transport == "sse":
        async with sse_client(url=parsed["command"]) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                for tool_info in result.tools:
                    tools.append(_make_tool(parsed, tool_info))

    return tools


def _run_async(coro: Any) -> Any:
    """Run an async coroutine from a sync context, handling event loops."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


def create_tools_from_config(
    config: dict,
    enabled_tools: Optional[list[str]] = None,
) -> list["MCPTool"]:
    """Create MCPTool instances from an MCP server config dict.

    Args:
        config: MCP server JSON config with keys like transport, command, etc.
        enabled_tools: If provided, only return tools whose names are in this
            list.  If ``None`` or empty, return all discovered tools.

    Returns:
        List of MCPTool instances ready for use by agents.
    """
    parsed = parse_mcp_config(config)
    tools = _run_async(_async_discover_tools(parsed))

    if enabled_tools:
        tools = [t for t in tools if t.mcp_tool_name in enabled_tools]

    return tools


async def async_discover_tools_info(config: dict) -> list[dict]:
    """Connect to an MCP server and return raw tool info dicts.

    Returns a list of dicts with keys: name, description.
    Useful for UI display without instantiating full MCPTool objects.
    """
    from mcp import ClientSession
    from mcp.client.sse import sse_client
    from mcp.client.stdio import StdioServerParameters, stdio_client

    parsed = parse_mcp_config(config)
    transport = parsed["transport"]
    tool_infos: list[dict] = []

    if transport == "stdio":
        server_params = StdioServerParameters(
            command=parsed["command"],
            args=parsed.get("args", []),
            env=parsed.get("env") or None,
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                for t in result.tools:
                    tool_infos.append(
                        {
                            "name": t.name,
                            "description": t.description or "",
                        }
                    )
    elif transport == "sse":
        async with sse_client(url=parsed["command"]) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                for t in result.tools:
                    tool_infos.append(
                        {
                            "name": t.name,
                            "description": t.description or "",
                        }
                    )

    return tool_infos


def discover_tools_info(config: dict) -> list[dict]:
    """Sync wrapper around async_discover_tools_info."""
    return _run_async(async_discover_tools_info(config))


def format_tool_list(
    tool_infos: list[dict],
    enabled_tools: Optional[list[str]] = None,
) -> str:
    """Format tool info dicts into a readable HTML string.

    Args:
        tool_infos: List of dicts with 'name' and 'description' keys.
        enabled_tools: If provided, marks which tools are enabled.
    """
    lines = [f"✅ Connected! Found <b>{len(tool_infos)}</b> tool(s):<br>"]
    for t in tool_infos:
        desc = (t.get("description") or "No description")[:120]
        if enabled_tools is not None:
            check = "✅" if t["name"] in enabled_tools else "⬜"
            lines.append(f"&nbsp;&nbsp;{check} <b>{t['name']}</b> — {desc}<br>")
        else:
            lines.append(f"&nbsp;&nbsp;• <b>{t['name']}</b> — {desc}<br>")
    if enabled_tools is not None:
        enabled_count = sum(1 for t in tool_infos if t["name"] in enabled_tools)
        lines.append(
            f"<br><i>{enabled_count}/{len(tool_infos)} tool(s) enabled. "
            'Add <code>"enabled_tools": ["tool_name", ...]</code> '
            "to your config JSON to limit tools.</i>"
        )
    else:
        lines.append(
            "<br><i>All tools enabled. Add "
            '<code>"enabled_tools": ["tool_name", ...]</code> '
            "to your config JSON to limit tools.</i>"
        )
    return "".join(lines)


# ---------------------------------------------------------------------------
# MCPTool class
# ---------------------------------------------------------------------------

# Process-wide bound on concurrent MCP service calls. Independent Q&A sessions
# share this gate so that, even when many questions are answered in parallel,
# no more than ``MAX_CONCURRENT_TOOL_CALLS`` tool requests hit services at once.
MAX_CONCURRENT_TOOL_CALLS = 4
# A threading primitive (rather than an asyncio semaphore) is required because
# worker threads each own a distinct event loop created by ``asyncio.run`` and
# an asyncio semaphore only works within a single loop. This gate is shared by
# every thread/loop, which is what actually bounds total in-flight service
# calls process-wide.
_tool_call_gate = threading.BoundedSemaphore(MAX_CONCURRENT_TOOL_CALLS)


class MCPTool(BaseTool):
    """A kotaemon BaseTool wrapper around a single MCP server tool.

    This tool holds the MCP server configuration and establishes
    a connection to invoke the tool on demand.

    Example usage::

        tool = MCPTool(
            name="search",
            description="Search the web",
            server_transport="stdio",
            server_command="uvx",
            server_args=["mcp-server-fetch"],
            mcp_tool_name="fetch",
        )
        result = tool.run("https://example.com")
    """

    name: str = ""
    description: str = ""
    args_schema: Optional[Type[BaseModel]] = None

    # MCP server connection details
    server_transport: str = "stdio"
    server_command: str = ""
    server_args: list[str] = []
    server_env: dict[str, str] = {}

    # The original MCP tool name (on the server)
    mcp_tool_name: str = ""

    def _parse_input(self, tool_input: Union[str, dict, None]):
        """Pass input through untouched.

        The base implementation validates *string* input against only the
        first schema field, which makes multi-parameter MCP queries (e.g. a
        search term plus a result count) fail with a spurious "missing
        parameter" error. Structured validation is instead performed by
        :meth:`_build_tool_args` *after* the JSON payload is parsed, and only
        a successfully validated payload is ever sent to the server.
        """
        return tool_input

    def _coerce_tool_args(self, tool_input: Union[str, dict, None]) -> dict:
        """Normalise the agent-supplied input into a structured arguments dict.

        Accepted inputs:
            - JSON object string -> parsed dict (structured args preserved)
            - JSON scalar/array string -> wrapped under the first schema field
            - plain string -> wrapped under the first schema field
            - dict -> returned as-is

        The structured dict is kept intact so nested objects, arrays and
        multiple parameters reach the MCP server exactly as authored.
        """
        if tool_input is None:
            return {}

        if isinstance(tool_input, dict):
            return tool_input

        if isinstance(tool_input, str):
            text = tool_input.strip()
            if text:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    return parsed
                if parsed is not None:
                    # Valid JSON but not an object (scalar/array): wrap it.
                    if self.args_schema and self.args_schema.model_fields:
                        first_field = next(
                            iter(self.args_schema.model_fields.keys())
                        )
                        return {first_field: parsed}
                    return {"input": parsed}

            # Plain (non-JSON) string: keep single-parameter tools working by
            # mapping the value onto the first declared field.
            if self.args_schema and self.args_schema.model_fields:
                first_field = next(iter(self.args_schema.model_fields.keys()))
                return {first_field: tool_input}
            return {"input": tool_input}

        raise MCPToolValidationError(
            f"Unsupported tool input type for {self.name}: "
            f"{type(tool_input).__name__}"
        )

    def _validate_tool_args(self, tool_args: dict) -> dict:
        """Validate arguments against the JSON-Schema-derived pydantic model.

        Runs *before* any connection to the MCP server is opened, so invalid
        arguments are rejected without producing any tool side effect.

        Returns the validated arguments. Fields that the agent did not supply
        are dropped so that explicit ``null`` values and structured payloads
        are forwarded to the server unchanged.
        """
        if not isinstance(tool_args, dict):
            raise MCPToolValidationError(
                f"Tool {self.name} expects structured object arguments, got "
                f"{type(tool_args).__name__}"
            )

        if self.args_schema is None:
            return tool_args

        try:
            validated = self.args_schema.model_validate(tool_args)
        except ValidationError as e:
            raise MCPToolValidationError(
                f"Invalid arguments for tool '{self.name}': {e}"
            ) from e

        # Preserve only keys that were actually provided (and optional values
        # explicitly set to None), forwarding the structured payload as-is.
        return {
            key: value
            for key, value in validated.model_dump().items()
            if key in tool_args
        }

    def _build_tool_args(self, tool_input: Union[str, dict, None]) -> dict:
        """Parse and validate tool input without touching the network."""
        tool_args = self._coerce_tool_args(tool_input)
        return self._validate_tool_args(tool_args)

    def run(
        self,
        tool_input: Union[str, dict, None] = None,
        verbose: Optional[bool] = None,
        **kwargs: Any,
    ) -> Any:
        """Run the MCP tool with structured-input aware handling.

        Unlike the base implementation, a dict input is forwarded whole rather
        than unpacked into keyword arguments, preserving nested/composite
        arguments exactly as the model produced them. Validation runs before
        any network connection; failed validation returns an error observation
        without ever calling the MCP server.
        """
        if tool_input is None and kwargs:
            tool_input = kwargs
        try:
            tool_args = self._build_tool_args(tool_input)
        except MCPToolValidationError as e:
            return f"Tool argument validation error: {e}"

        try:
            return _run_async(self._arun_tool_with_args(tool_args))
        except ToolException as e:
            return self._handle_tool_error(e)

    def _run_tool(self, tool_input: Union[str, dict, None] = None, **kwargs: Any):
        """Compatibility entry point for direct ``_run_tool`` callers."""
        return self.run(tool_input, **kwargs)

    async def _arun_tool_with_args(self, tool_args: dict) -> str:
        """Async implementation: connect, call the tool, return the result.

        A process-wide semaphore bounds concurrent service calls; arguments
        are already validated by the time this method runs.
        """
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        from mcp.client.stdio import StdioServerParameters, stdio_client

        # Poll the threading gate from inside the event loop. A threading
        # primitive is required because worker threads own distinct loops,
        # while polling (rather than blocking) keeps each loop responsive and
        # avoids nested-thread-pool starvation under heavy concurrency.
        while not _tool_call_gate.acquire(timeout=0.01):
            await asyncio.sleep(0.01)
        try:
            if self.server_transport == "stdio":
                cmd = self.server_command
                cmd_args = self.server_args
                # Auto-split if full command string with no separate args
                if not cmd_args and " " in cmd:
                    parts = shlex.split(cmd)
                    cmd = parts[0]
                    cmd_args = parts[1:]

                server_params = StdioServerParameters(
                    command=cmd,
                    args=cmd_args,
                    env=self.server_env if self.server_env else None,
                )
                async with stdio_client(server_params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(
                            self.mcp_tool_name, tool_args
                        )
                        return self._format_result(result)
            elif self.server_transport == "sse":
                async with sse_client(url=self.server_command) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(
                            self.mcp_tool_name, tool_args
                        )
                        return self._format_result(result)
            else:
                return f"Unsupported transport: {self.server_transport}"
        finally:
            _tool_call_gate.release()

    def _format_result(self, result: Any) -> str:
        """Format MCP CallToolResult into a string."""
        if result.isError:
            return f"MCP Tool Error: {result.content}"

        parts = []
        for content in result.content:
            if hasattr(content, "text"):
                parts.append(content.text)
            elif hasattr(content, "data"):
                parts.append(f"[Binary data: {content.mimeType}]")
            else:
                parts.append(str(content))
        return "\n".join(parts)
