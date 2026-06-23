"""Chat-model providers.

``ScriptedChatModel`` is a deterministic, dependency-free ``BaseChatModel`` used
for CI and offline demos. It mimics a real tool-calling loop: on the first turn
it emits a tool call chosen from the user's question; once a tool result
(``ToolMessage``) is in the history it returns a final answer. This lets the
*entire* LangGraph agent loop run with no API keys and no network.

``get_model`` returns the scripted model, ChatOpenAI, or ChatAnthropic based on
settings; the heavy SDKs are lazy-imported.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings

_MATH_RE = re.compile(r"[-+*/().\d\s]{3,}")


def _looks_like_math(text: str) -> bool:
    return bool(re.search(r"\d", text)) and bool(re.search(r"[-+*/]", text))


def _extract_expression(text: str) -> str:
    matches = _MATH_RE.findall(text)
    if not matches:
        return text
    return max(matches, key=len).strip()


class ScriptedChatModel(BaseChatModel):
    """A fake tool-calling model with fully deterministic behaviour."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    # The agent calls ``model.bind_tools(tools)``. We emit tool calls directly,
    # so we just accept and ignore the schemas.
    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last = messages[-1]

        # A tool already ran -> produce the final answer from its output.
        if isinstance(last, ToolMessage):
            answer = AIMessage(content=f"Based on the tool result: {last.content}")
            return ChatResult(generations=[ChatGeneration(message=answer)])

        # Otherwise pick a tool based on the most recent human message.
        question = ""
        for m in reversed(messages):
            if m.type == "human":
                question = str(m.content)
                break

        if _looks_like_math(question):
            call = {
                "name": "calculator",
                "args": {"expression": _extract_expression(question)},
                "id": "call_calc_1",
                "type": "tool_call",
            }
        else:
            call = {
                "name": "search_knowledge_base",
                "args": {"query": question},
                "id": "call_search_1",
                "type": "tool_call",
            }
        ai = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=ai)])


def get_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI  # lazy

        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY required for llm_provider=openai")
        return ChatOpenAI(
            model=settings.openai_model,
            temperature=settings.temperature,
            api_key=settings.openai_api_key,
        )
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # lazy

        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY required for llm_provider=anthropic")
        return ChatAnthropic(
            model=settings.anthropic_model,
            temperature=settings.temperature,
            api_key=settings.anthropic_api_key,
        )
    return ScriptedChatModel()
