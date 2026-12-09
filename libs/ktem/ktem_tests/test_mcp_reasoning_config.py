"""Regression tests for MCP config handling in reasoning pipelines.

The pipeline builder must not mutate the shared MCP manager configuration
(notably ``enabled_tools``); otherwise the tool filter is silently lost on the
next conversation or regeneration. These tests exercise the exact code shape
used by both the ReAct and ReWOO pipelines while stubbing the heavy UI/LLM
dependencies.
"""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest

MCP_TOOL_PREFIX = "[MCP] "
SERVER_NAME = "demo"
TOOL_CHOICE = f"{MCP_TOOL_PREFIX}{SERVER_NAME}"


class _FakeMCPTool:
    def __init__(self, name: str):
        self.mcp_tool_name = name
        self.name = name


def _create_tools_from_config(config: dict, enabled_tools=None):
    """Stand-in for the real factory, recording what it was given."""
    _create_tools_from_config.calls.append(
        {"config": config, "enabled_tools": enabled_tools}
    )
    tools = [_FakeMCPTool("search"), _FakeMCPTool("other")]
    if enabled_tools:
        tools = [t for t in tools if t.mcp_tool_name in enabled_tools]
    return tools


_create_tools_from_config.calls = []


class _FakeManager:
    def __init__(self, config: dict):
        self._config = config

    def get(self, name: str):
        assert name == SERVER_NAME
        return {"name": name, "config": self._config}


def _build_tools(selected_tools: list[str], manager: _FakeManager) -> list:
    """Mirror the (fixed) tool-assembly block in react.py / rewoo.py."""
    tools = []
    for tool_name in selected_tools:
        if tool_name.startswith(MCP_TOOL_PREFIX):
            server_name = tool_name[len(MCP_TOOL_PREFIX):]
            entry = manager.get(server_name)
            if entry:
                config = deepcopy(entry["config"])
                enabled_tools = config.pop("enabled_tools", None)
                tools.extend(_create_tools_from_config(config, enabled_tools))
    return tools


@pytest.fixture(autouse=True)
def _reset_calls():
    _create_tools_from_config.calls.clear()
    yield
    _create_tools_from_config.calls.clear()


def test_shared_mcp_config_is_not_mutated() -> None:
    """Building the pipeline twice keeps enabled_tools in the shared config."""
    shared_config = {"command": "uvx", "enabled_tools": ["search"]}
    manager = _FakeManager(shared_config)

    first = _build_tools([TOOL_CHOICE], manager)
    second = _build_tools([TOOL_CHOICE], manager)

    # Filtering applied on every build (consecutive Q&A / regeneration).
    assert len(first) == 1 and first[0].mcp_tool_name == "search"
    assert len(second) == 1 and second[0].mcp_tool_name == "search"
    assert all(call["enabled_tools"] == ["search"] for call in
               _create_tools_from_config.calls)
    # The manager's shared object is untouched.
    assert shared_config == {"command": "uvx", "enabled_tools": ["search"]}


def test_factory_receives_a_copy_not_the_shared_object() -> None:
    """The config handed to the factory is a distinct object."""
    shared_config = {"command": "uvx", "enabled_tools": ["search"]}
    manager = _FakeManager(shared_config)

    _build_tools([TOOL_CHOICE], manager)

    passed_config = _create_tools_from_config.calls[0]["config"]
    assert passed_config is not shared_config
    assert "enabled_tools" not in passed_config  # popped only from the copy


def test_missing_enabled_tools_defaults_to_none() -> None:
    """Configs without an enabled_tools key still build without error."""
    shared_config = {"command": "uvx"}
    manager = _FakeManager(shared_config)

    tools = _build_tools([TOOL_CHOICE], manager)
    assert {t.mcp_tool_name for t in tools} == {"search", "other"}
    assert _create_tools_from_config.calls[0]["enabled_tools"] is None
    assert shared_config == {"command": "uvx"}


@pytest.mark.parametrize(
    "relative_path",
    [
        "libs/ktem/ktem/reasoning/react.py",
        "libs/ktem/ktem/reasoning/rewoo.py",
    ],
)
def test_pipeline_source_copies_mcp_config(relative_path: str) -> None:
    """Guard test: real pipeline sources deepcopy the shared MCP config."""
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    source = (repo_root / relative_path).read_text()
    assert "deepcopy(entry[\"config\"])" in source
    # The old mutating pattern must be gone.
    assert 'config = entry["config"]' not in source
