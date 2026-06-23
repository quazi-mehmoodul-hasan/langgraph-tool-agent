"""High-level entrypoint: build the graph and run a question through it."""
from __future__ import annotations

import sys
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.config import get_settings
from app.graph import SYSTEM_PROMPT, build_graph
from app.models import get_model
from app.tools import ALL_TOOLS


@dataclass
class AgentResult:
    answer: str
    tools_used: list[str]
    steps: int


def run(question: str) -> AgentResult:
    settings = get_settings()
    app = build_graph(
        model=get_model(settings),
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        max_steps=settings.max_steps,
    )
    final = app.invoke(
        {"messages": [HumanMessage(content=question)], "steps": 0},
        {"recursion_limit": settings.recursion_limit},
    )
    messages = final["messages"]
    answer = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            answer = str(m.content)
            break
    tools_used = [
        m.name for m in messages if isinstance(m, ToolMessage) and m.name
    ]
    return AgentResult(answer=answer, tools_used=tools_used, steps=final.get("steps", 0))


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is a ReAct agent?"
    result = run(question)
    print(f"Q: {question}")
    print(f"A: {result.answer}")
    print(f"tools used: {result.tools_used} | steps: {result.steps}")


if __name__ == "__main__":
    main()
