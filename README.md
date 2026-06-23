# LangGraph Tool-Calling Agent

![ci](https://github.com/quazi-mehmoodul-hasan/langgraph-tool-agent/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

A small, **stateful tool-calling agent** built with **LangGraph** + **LangChain**. It implements the classic ReAct loop — the model decides whether to call a tool, the tool runs, the result is fed back, and the loop repeats until the model can answer — with explicit routing and hard loop guards.

It runs **with no API keys and no network** by default (a deterministic scripted model), so `pytest` and CI pass anywhere. Flip one env var to drive it with real OpenAI or Anthropic models.

## The graph

```
START → agent → (tool calls?) ──yes──▶ tools ──▶ agent
                  │
                  └──no──▶ END
```

- **agent** — invokes the tool-bound chat model on the conversation so far.
- **tools** — LangGraph's prebuilt `ToolNode`; executes the tool calls on the last AI message and appends the results as `ToolMessage`s.
- **should_continue** — conditional edge: route back to `tools` if the model asked for one, otherwise finish.
- **step guard** — a `steps` counter forces a stop independent of LangGraph's own `recursion_limit` (defence in depth against runaway loops).

The agent has two tools, so it must actually *choose*: a knowledge-base `search` and a safe `calculator` (AST-based, no `eval`).

## Quickstart (offline, no keys)

```bash
pip install -r requirements.txt
make test                              # 9 tests, fully offline
make demo                              # run a few questions through the agent
make run Q="What is a ReAct agent?"    # ask one
```

Example output:

```
Q: Tell me about LangGraph
A: Based on the tool result: LangGraph is a low-level orchestration framework...
   tools used: ['search_knowledge_base'] | steps: 2
```

## Going live (real models)

Copy `.env.example` to `.env` and set:

```dotenv
LLM_PROVIDER=anthropic      # or: openai
ANTHROPIC_API_KEY=sk-ant-...
```

The same graph runs unchanged — only the model behind the `agent` node changes. With a real model, tool selection is driven by the model's own function-calling instead of the scripted heuristic.

## How the offline model works

`ScriptedChatModel` is a real `langchain_core` `BaseChatModel`. On the first turn it emits a tool call chosen from the question (math → `calculator`, otherwise → `search`); once a `ToolMessage` is in the history it returns a final answer. Because it's a genuine chat-model subclass, the LangGraph loop, `ToolNode`, conditional edges, and message reducers are all exercised for real — just deterministically.

## Layout

```
app/
  config.py   env-driven settings (provider, step/recursion limits)
  tools.py    @tool search_knowledge_base + safe calculator
  models.py   ScriptedChatModel + OpenAI/Anthropic factory
  graph.py    StateGraph: agent node, ToolNode, conditional loop, step guard
  agent.py    run() entrypoint + CLI
scripts/demo.py
tests/        offline tool + full-loop tests
```

## Testing

```bash
pytest -q
```

Covers tool correctness (including rejecting unsafe calculator input), routing to the right tool, the full Human → AI(tool call) → Tool → AI(answer) sequence, and the step guard stopping a deliberately runaway model.

## License

MIT
