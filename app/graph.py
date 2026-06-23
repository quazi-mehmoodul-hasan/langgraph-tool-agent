"""The agent graph.

A classic tool-calling (ReAct-style) loop expressed as a LangGraph
``StateGraph``:

    START → agent → (tool calls?) ──yes──▶ tools ──▶ agent
                       │
                       └──no──▶ END

* ``agent`` invokes the tool-bound chat model.
* ``tools`` is LangGraph's prebuilt ``ToolNode``, which executes any tool calls
  on the last AI message and appends the results as ``ToolMessage``s.
* ``should_continue`` routes back to the tools or finishes.
* A ``steps`` counter enforces a hard stop independent of LangGraph's own
  ``recursion_limit`` — defence in depth against runaway loops.
"""
from __future__ import annotations

from typing import Annotated, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the available tools when they help answer "
    "the question. Once you have what you need, give a concise final answer."
)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


def _make_agent_node(
    model: BaseChatModel, tools: list, system_prompt: str, max_steps: int
) -> Callable[[AgentState], dict]:
    bound = model.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        steps = state.get("steps", 0)
        if steps >= max_steps:
            return {
                "messages": [AIMessage(content="Stopping: step limit reached.")],
                "steps": steps + 1,
            }
        history = state["messages"]
        if not any(m.type == "system" for m in history):
            history = [SystemMessage(content=system_prompt), *history]
        response = bound.invoke(history)
        return {"messages": [response], "steps": steps + 1}

    return agent_node


def _should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


def build_graph(
    model: BaseChatModel,
    tools: list,
    system_prompt: str = SYSTEM_PROMPT,
    max_steps: int = 6,
):
    graph = StateGraph(AgentState)
    graph.add_node("agent", _make_agent_node(model, tools, system_prompt, max_steps))
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
