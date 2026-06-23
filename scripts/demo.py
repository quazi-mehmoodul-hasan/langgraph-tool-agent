"""Offline demo: runs a few questions through the agent (no keys needed).

    python -m scripts.demo
"""
from __future__ import annotations

from app.agent import run

QUESTIONS = [
    "What is a ReAct agent?",
    "Tell me about tool calling",
    "What is 12 * (3 + 4)?",
]


def main() -> None:
    for q in QUESTIONS:
        result = run(q)
        print(f"Q: {q}")
        print(f"A: {result.answer}")
        print(f"   tools: {result.tools_used} | steps: {result.steps}\n")


if __name__ == "__main__":
    main()
