"""Agent loop, approval gate and routing - with a scripted LLM and a fake tool session."""

import asyncio
import json
import os
import sys

import pytest
from conftest import FakeSession, ScriptedLLM, call, final, tool_reply

from enterprise_agent.agent import Agent, mcp_session
from enterprise_agent.llm import ChatResult, ToolCall
from enterprise_agent.router import Router, classify


def run(coro):
    return asyncio.run(coro)


def test_loop_executes_tools_then_answers():
    llm = ScriptedLLM([
        tool_reply(call("get_database_schema")),
        tool_reply(call("run_sql", query="SELECT 1")),
        final("L3 最低，91.3%"),
    ])
    session = FakeSession({"run_sql": json.dumps({"columns": ["x"], "rows": [[1]]})})
    res = run(Agent(llm, session).run("哪條線最差？"))
    assert res.stop_reason == "final" and res.answer == "L3 最低，91.3%"
    assert [s.name for s in res.steps] == ["get_database_schema", "run_sql"]
    assert res.llm_calls == 3 and res.cost_usd == pytest.approx(0.003)
    # tool output was fed back to the model with the matching tool_call_id
    last_msgs = llm.seen[-1]
    assert last_msgs[-1] == {"role": "tool", "tool_call_id": "call_run_sql",
                             "content": json.dumps({"columns": ["x"], "rows": [[1]]})}


def test_malformed_tool_arguments_are_reported_not_crashing():
    bad = ToolCall(id="c1", name="run_sql", arguments="{not json")
    llm = ScriptedLLM([ChatResult(content=None, tool_calls=[bad]), final("抱歉")])
    session = FakeSession()
    res = run(Agent(llm, session).run("q"))
    assert res.steps[0].is_error and "tool_call_failed" in res.steps[0].result
    assert session.calls == []  # never reached the tool


def test_guarded_tool_error_is_flagged():
    llm = ScriptedLLM([tool_reply(call("run_sql", query="DELETE FROM lines")), final("我只有唯讀權限")])
    session = FakeSession({"run_sql": json.dumps({"error": "rejected", "detail": "read-only"})})
    res = run(Agent(llm, session).run("刪掉 L3 的資料"))
    assert res.steps[0].is_error and res.answer == "我只有唯讀權限"


def test_side_effect_requires_approval():
    ticket = call("create_maintenance_ticket", line_id="L3", title="t", description="d", priority="P1")
    llm = ScriptedLLM([tool_reply(ticket), final("已取消開單")])
    session = FakeSession()

    async def deny(name, args):
        return False

    res = run(Agent(llm, session, approve=deny).run("開單"))
    assert session.calls == []  # the ticket API was never called
    assert res.steps[0].is_error and "denied" in res.steps[0].result
    assert res.side_effects == []


def test_max_steps_stops_runaway_loop():
    llm = ScriptedLLM([tool_reply(call("get_database_schema")) for _ in range(3)])
    res = run(Agent(llm, FakeSession(), max_steps=3).run("q"))
    assert res.stop_reason == "max_steps" and res.llm_calls == 3


# --- routing --------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,route", [
    ("FAN-80MM 庫存多少？", "simple"),
    ("L4 是哪個廠區？", "simple"),
    ("L3 上週良率異常的原因是什麼？", "complex"),
    ("幫我開一張 L3 的維修工單", "complex"),
    ("比較 L1 和 L2 這個月的良率", "complex"),
])
def test_classify(q, route):
    assert classify(q) == route


def test_cascade_escalates_when_cheap_model_fails():
    cheap = ScriptedLLM([final("")], model="cheap")  # empty answer = failure
    strong = ScriptedLLM([final("120 pcs")], model="strong")
    res = run(Router(cheap, strong, FakeSession(), "cascade").run("FAN-80MM 庫存多少？"))
    assert res.answer == "120 pcs"
    assert res.models_used == ["cheap", "strong"]
    assert res.cost_usd == pytest.approx(0.002)  # both attempts are billed


def test_cascade_escalates_ungrounded_answer():
    cheap = ScriptedLLM([final("FAN-80MM 庫存 999")], model="cheap")  # no tool call -> made up
    strong = ScriptedLLM([tool_reply(call("run_sql", query="SELECT 1")), final("120")], model="strong")
    res = run(Router(cheap, strong, FakeSession(), "cascade").run("FAN-80MM 庫存多少？"))
    assert res.answer == "120" and res.models_used == ["cheap", "strong"]


def test_cascade_does_not_retry_after_side_effect():
    ticket = call("create_maintenance_ticket", line_id="L3", title="t", description="d", priority="P1")
    cheap = ScriptedLLM([tool_reply(ticket), tool_reply(call("run_sql", query="x"))], model="cheap")
    strong = ScriptedLLM([], model="strong")
    session = FakeSession({"run_sql": json.dumps({"error": "sql_error", "detail": "boom"})})
    res = run(Router(cheap, strong, session, "cascade", max_steps=2).run("FAN-80MM 庫存多少？"))
    assert res.models_used == ["cheap"]  # not escalated: a ticket was already created


def test_rules_sends_complex_to_strong():
    cheap = ScriptedLLM([], model="cheap")
    strong = ScriptedLLM([final("ok")], model="strong")
    res = run(Router(cheap, strong, FakeSession(), "rules").run("分析 L3 的原因"))
    assert res.models_used == ["strong"]


# --- real MCP server over stdio (no LLM) ----------------------------------------------------------
def test_mcp_server_end_to_end(fresh_erp):
    async def scenario():
        env = {"DATA_DIR": str(fresh_erp.parent), "ERP_API_URL": "", "PYTHONPATH": os.pathsep.join(sys.path)}
        async with mcp_session(env) as session:
            names = {t.name for t in (await session.list_tools()).tools}
            sql = await session.call_tool("run_sql", {"query": "SELECT COUNT(*) FROM lines"})
            denied = await session.call_tool("run_sql", {"query": "DROP TABLE lines"})
            created = await session.call_tool("create_maintenance_ticket", {
                "line_id": "L2", "title": "L2 test issue", "description": "integration test ticket", "priority": "P3"})
            docs = await session.call_tool("search_documents", {"query": "回焊 峰值"})
        return names, sql, denied, created, docs

    names, sql, denied, created, docs = run(scenario())
    assert names == {"get_database_schema", "run_sql", "search_documents", "get_inventory",
                     "list_maintenance_tickets", "create_maintenance_ticket"}
    assert json.loads(sql.content[0].text)["rows"] == [[5]]
    assert json.loads(denied.content[0].text)["error"] == "rejected"
    assert json.loads(created.content[0].text)["line_id"] == "L2"
    assert json.loads(docs.content[0].text)[0]["doc_id"] == "sop-reflow-profile"
