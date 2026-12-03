"""Shared fixtures. Everything runs offline: scripted fake LLM, fresh SQLite files per test session."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from enterprise_agent.datagen import build_erp_db, build_factory_db
from enterprise_agent.llm import ChatResult, ToolCall


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    build_factory_db(d / "factory.db")
    build_erp_db(d / "erp.db")
    return d


@pytest.fixture()
def fresh_erp(data_dir):
    build_erp_db(data_dir / "erp.db")
    return data_dir / "erp.db"


def call(name: str, **args) -> ToolCall:
    return ToolCall(id=f"call_{name}", name=name, arguments=json.dumps(args, ensure_ascii=False))


@dataclass
class ScriptedLLM:
    """Returns pre-scripted replies in order; records the messages it was given."""

    script: list[ChatResult]
    model: str = "fake/model"
    seen: list[list[dict]] = field(default_factory=list)
    response_formats: list = field(default_factory=list)

    async def chat(self, messages, tools=None, response_format=None):
        self.response_formats.append(response_format)
        self.seen.append([dict(m) for m in messages])
        if not self.script:
            raise AssertionError("LLM called more times than scripted")
        return self.script.pop(0)


def tool_reply(*calls: ToolCall, cost: float = 0.001) -> ChatResult:
    return ChatResult(content=None, tool_calls=list(calls), prompt_tokens=100, completion_tokens=10, cost_usd=cost)


def final(text: str, cost: float = 0.001) -> ChatResult:
    return ChatResult(content=text, prompt_tokens=100, completion_tokens=20, cost_usd=cost)


class FakeSession:
    """Stands in for an MCP ClientSession: returns canned tool output."""

    def __init__(self, outputs: dict[str, str] | None = None):
        self.outputs = outputs or {}
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        tools = [SimpleNamespace(name=n, description=f"{n} tool", input_schema={"type": "object", "properties": {}})
                 for n in ("get_database_schema", "run_sql", "search_documents", "create_maintenance_ticket")]
        return SimpleNamespace(tools=tools)

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments or {}))
        text = self.outputs.get(name, json.dumps({"ok": True}))
        return SimpleNamespace(content=[SimpleNamespace(text=text)], is_error=False)
