from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import run
from app.graph import build_graph
from app.models import ScriptedChatModel
from app.tools import ALL_TOOLS


def test_knowledge_question_routes_to_search_then_answers():
    result = run("Tell me about LangGraph")
    assert "search_knowledge_base" in result.tools_used
    assert "orchestration framework" in result.answer.lower()
    # Human -> AI(tool_call) -> Tool -> AI(final) == 2 agent steps.
    assert result.steps == 2


def test_math_question_routes_to_calculator():
    result = run("What is 12 * 7?")
    assert "calculator" in result.tools_used
    assert "84" in result.answer


def test_message_sequence_is_a_proper_react_loop():
    app = build_graph(ScriptedChatModel(), ALL_TOOLS, max_steps=6)
    final = app.invoke(
        {"messages": [HumanMessage(content="explain tool calling")], "steps": 0}
    )
    types = [m.type for m in final["messages"]]
    # human, ai (with tool call), tool, ai (final)
    assert types[0] == "human"
    assert types[-1] == "ai"
    assert "tool" in types
    # exactly one tool round-trip
    assert types.count("tool") == 1
    # the final AI message carries no further tool calls
    assert not getattr(final["messages"][-1], "tool_calls", None)


def test_step_guard_stops_runaway_loops():
    # A model that ALWAYS asks for a tool would loop forever without the guard.
    class AlwaysToolModel(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.outputs import ChatGeneration, ChatResult

            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": "x"},
                        "id": "loop",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

    app = build_graph(AlwaysToolModel(), ALL_TOOLS, max_steps=3)
    final = app.invoke(
        {"messages": [HumanMessage(content="loop please")], "steps": 0},
        {"recursion_limit": 50},
    )
    assert final["steps"] >= 3
    assert "step limit reached" in final["messages"][-1].content.lower()
