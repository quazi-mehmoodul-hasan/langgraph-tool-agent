"""Tools the agent can call.

Two tools so the agent has to *choose*: a knowledge-base search and a safe
calculator. Both are dependency-free and deterministic. Defined with the
LangChain ``@tool`` decorator so they expose JSON schemas the model can call.
"""
from __future__ import annotations

import ast
import operator
import re

from langchain_core.tools import tool

# A tiny in-memory corpus. In a real system this would be a vector store or DB.
_CORPUS: dict[str, str] = {
    "langgraph": "LangGraph is a low-level orchestration framework for building "
    "stateful, controllable agents as graphs of nodes and edges.",
    "langchain": "LangChain provides the building blocks for LLM apps: chat "
    "model interfaces, tools, prompts, and output parsers.",
    "react agent": "A ReAct agent interleaves reasoning and acting: it decides "
    "whether to call a tool, observes the result, and loops until it can answer.",
    "tool calling": "Tool calling lets a model emit a structured request to run "
    "a named function with arguments, whose result is fed back into context.",
    "rag": "Retrieval-augmented generation grounds answers in retrieved "
    "documents so the model cites sources instead of hallucinating.",
}


@tool
def search_knowledge_base(query: str) -> str:
    """Search the internal knowledge base for information relevant to the query."""
    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    best_key, best_score = None, 0
    for key, text in _CORPUS.items():
        score = len(q_terms & set(re.findall(r"[a-z0-9]+", (key + " " + text).lower())))
        if score > best_score:
            best_key, best_score = key, score
    if best_key is None:
        return "No relevant entry found in the knowledge base."
    return _CORPUS[best_key]


# --- safe arithmetic (no eval) --------------------------------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression (e.g. '12 * (3 + 4)')."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError):
        return f"Could not evaluate expression: {expression!r}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


ALL_TOOLS = [search_knowledge_base, calculator]
