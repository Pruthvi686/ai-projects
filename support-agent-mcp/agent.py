"""LangGraph agent: plan, ask a person before risky tools, run the tool over MCP, repeat."""
import asyncio
import json
import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from mcp import Client

from models import default_planner
from server import build_server, create_db

NEEDS_APPROVAL = {"issue_refund"}
MAX_STEPS = 6


class State(TypedDict):
    messages: Annotated[list, operator.add]
    steps: int


async def build_agent(client, planner=None):
    planner = planner or default_planner()
    tools = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
             for t in (await client.list_tools()).tools]
    known = {t["function"]["name"] for t in tools}

    async def plan(state):
        if state["steps"] >= MAX_STEPS:  # Stops loops and runaway cost.
            return {"messages": [{"role": "assistant", "content": "I need to hand this to a person."}], "steps": state["steps"]}
        message = await asyncio.to_thread(planner, state["messages"], tools)
        return {"messages": [message], "steps": state["steps"] + 1}

    async def act(state):
        calls = state["messages"][-1]["tool_calls"]
        risky = [{"tool": c["function"]["name"], "arguments": c["function"]["arguments"]}
                 for c in calls if c["function"]["name"] in NEEDS_APPROVAL]
        # The graph pauses here and is saved. No tool has run yet, so resuming repeats nothing.
        approved = interrupt(risky) if risky else True
        out = []
        for c in calls:
            name = c["function"]["name"]
            if name not in known:
                result = {"error": f"Unknown tool {name}"}
            elif name in NEEDS_APPROVAL and approved is not True:
                result = {"error": "A person declined this action"}
            else:
                result = await run_tool(name, c["function"]["arguments"])
            out.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
        return {"messages": out}

    async def run_tool(name, arguments):
        try:
            reply = await client.call_tool(name, json.loads(arguments))
        except json.JSONDecodeError:
            return {"error": "Arguments were not valid JSON"}
        text = reply.content[0].text if reply.content else ""
        return {"error": text} if reply.is_error else json.loads(text)

    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda s: "act" if s["messages"][-1].get("tool_calls") else END, ["act", END])
    graph.add_edge("act", "plan")
    return graph.compile(checkpointer=InMemorySaver())


async def ask(agent, question, approve, thread="1"):
    """Run one request. `approve` receives the pending actions and returns True or False."""
    config = {"configurable": {"thread_id": thread}}
    state = await agent.ainvoke({"messages": [{"role": "user", "content": question}], "steps": 0}, config)
    while state.get("__interrupt__"):
        state = await agent.ainvoke(Command(resume=approve(state["__interrupt__"][0].value)), config)
    return state["messages"]


async def main():
    def approve(actions):
        return input(f"  Approve {actions}? [y/N] ").strip().lower() == "y"

    async with Client(build_server(create_db(), "maya")) as client:
        agent = await build_agent(client)
        for i, question in enumerate(["What did I order?", "Refund order A100 please", "Refund order A101", "Refund order B200"]):
            print("You:  ", question)
            print("Agent:", (await ask(agent, question, approve, str(i)))[-1]["content"])


if __name__ == "__main__":
    asyncio.run(main())
