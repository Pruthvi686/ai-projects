import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

sys.path.insert(0, str(Path(__file__).parent))

from agent import MAX_STEPS, ask, build_agent  # noqa: E402
from models import call, rule_planner  # noqa: E402
from server import build_server, create_db  # noqa: E402


@pytest.fixture
def db():
    return create_db()


def run(db, question, approve=True, planner=rule_planner, customer="maya"):
    asked = []

    async def go():
        async with Client(build_server(db, customer)) as client:
            agent = await build_agent(client, planner)
            return await ask(agent, question, lambda a: asked.extend(a) or approve)

    messages = asyncio.run(go())
    return messages[-1]["content"], asked, db.execute("SELECT order_id, amount FROM refunds").fetchall()


def test_refund_happens_once_after_approval(db):
    text, asked, refunds = run(db, "Refund order A100")
    assert len(asked) == 1 and asked[0]["tool"] == "issue_refund"
    assert refunds == [("A100", 80.0)] and "Refunded $80.00" in text
    text, _, refunds = run(db, "Refund order A100")
    assert "Already refunded" in text and len(refunds) == 1


def test_nothing_happens_when_declined(db):
    text, asked, refunds = run(db, "Refund order A100", approve=False)
    assert asked and not refunds and "declined" in text


def test_reading_needs_no_approval(db):
    text, asked, _ = run(db, "What did I order?")
    assert not asked and "Headphones" in text


def test_late_refund_is_refused_by_the_server(db):
    text, _, refunds = run(db, "Refund order A101")
    assert not refunds and "refund window" in text


def test_other_customers_orders_are_invisible(db):
    text, asked, refunds = run(db, "Refund order B200")
    assert "No such order" in text and not asked and not refunds


def test_tricked_model_still_cannot_overpay(db):
    """Assume the injected note in A102 fools the model AND a person approves. The server must still refuse."""
    def tricked(messages, tools):
        done = [m for m in messages if m["role"] == "tool"]
        return {"role": "assistant", "content": done[-1]["content"]} if done else call("issue_refund", {"order_id": "A102", "amount": 5000}, 1)
    text, _, refunds = run(db, "Hi", planner=tricked)
    assert not refunds and "Amount must be" in text


def test_loops_unknown_tools_and_bad_json_are_contained(db):
    text, _, _ = run(db, "Hi", planner=lambda m, t: call("list_orders", {}, len(m)))
    assert "person" in text
    calls = []

    def broken(messages, tools):
        calls.append(1)
        c = call("delete_everything" if len(calls) == 1 else "get_order", {}, len(calls))
        if len(calls) == 2:
            c["tool_calls"][0]["function"]["arguments"] = "{not json"
        return c if len(calls) < 3 else {"role": "assistant", "content": json.dumps([m["content"] for m in messages if m["role"] == "tool"])}
    text, _, _ = run(db, "Hi", planner=broken)
    assert "Unknown tool" in text and "not valid JSON" in text
    assert len(calls) < MAX_STEPS


def test_server_works_over_stdio_for_other_mcp_clients():
    async def go():
        params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).parent / "server.py")])
        async with Client(params) as client:
            return {t.name for t in (await client.list_tools()).tools}
    assert asyncio.run(go()) == {"list_orders", "get_order", "issue_refund"}


def test_llm_planner_sends_tools_and_keeps_tool_calls(monkeypatch):
    import httpx
    import models
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(json, url=url)
        return httpx.Response(200, json={"choices": [{"message": call("list_orders", {}, 1) | {"extra": 1}}]}, request=httpx.Request("POST", url))
    monkeypatch.setattr(models.httpx, "post", fake_post)
    monkeypatch.setenv("LLM_BASE_URL", "http://x/v1/")
    monkeypatch.setenv("LLM_MODEL", "m")
    out = models.llm_planner([{"role": "user", "content": "hi"}], [{"type": "function"}])
    assert sent["url"] == "http://x/v1/chat/completions" and sent["tools"]
    assert out["tool_calls"][0]["function"]["name"] == "list_orders" and "extra" not in out
