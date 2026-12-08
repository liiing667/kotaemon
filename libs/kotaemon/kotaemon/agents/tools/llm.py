from typing import AnyStr, Optional, Type

from pydantic import BaseModel, Field

from kotaemon.agents.tools.base import ToolException
from kotaemon.llms import BaseLLM

from .base import BaseTool


class LLMArgs(BaseModel):
    query: str = Field(..., description="a search question or prompt")


class LLMTool(BaseTool):
    name: str = "llm"
    description: str = (
        "A pretrained LLM like yourself. Useful when you need to act with "
        "general world knowledge and common sense. Prioritize it when you "
        "are confident in solving the problem "
        "yourself. Input can be any instruction."
    )
    llm: BaseLLM
    args_schema: Optional[Type[BaseModel]] = LLMArgs
    dummy_mode: bool = True

    def _run_tool(self, query: AnyStr) -> str:
        try:
            if not self.dummy_mode:
                response = self.llm(query)
            else:
                response = None
        except Exception as exc:
            raise ToolException(f"LLM Tool call failed: {exc}") from exc

        if response is None:
            # The default/demo configuration intentionally uses this
            # deterministic placeholder and never invokes the configured model.
            return "<->"

        output = getattr(response, "text", None)
        if output is None:
            output = str(response)
        return output
