from __future__ import annotations

from app.tools import calculator, search_knowledge_base


def test_calculator_basic():
    assert calculator.invoke({"expression": "12 * (3 + 4)"}) == "84"


def test_calculator_integer_result_has_no_decimal():
    assert calculator.invoke({"expression": "10 / 2"}) == "5"


def test_calculator_rejects_unsafe_input():
    out = calculator.invoke({"expression": "__import__('os').system('ls')"})
    assert out.startswith("Could not evaluate")


def test_search_finds_relevant_entry():
    out = search_knowledge_base.invoke({"query": "what is langgraph"})
    assert "orchestration framework" in out.lower()


def test_search_handles_no_match():
    out = search_knowledge_base.invoke({"query": "zzzz qqqq"})
    assert "no relevant entry" in out.lower()
