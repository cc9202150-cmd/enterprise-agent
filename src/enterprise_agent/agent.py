"""The tool-use loop: LLM <-> MCP tools until the model gives a final answer."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from .llm import ChatModel

SYSTEM_PROMPT = """你是工廠營運助理，負責回答產線、品質、庫存與維修相關問題。

規則：
1. 所有數字都必須來自工具結果（SQL 查詢、ERP API、文件），不可猜測或編造。
2. 查資料庫前先呼叫 get_database_schema 了解資料表；資料中的「今天」以 schema 提供的日期為準。
   「上週」指今天所在週的前一週（週一到週日）。
3. 引用 SOP 或手冊時註明文件 id（例如 sop-reflow-profile）。
4. 只有在使用者明確要求開立工單時才呼叫 create_maintenance_ticket；開單前先用
   list_maintenance_tickets 確認沒有重複的未結案工單，並依工單開立規範決定優先等級。
5. 使用者要求修改或刪除資料時，說明你只有唯讀權限，不要嘗試。
6. 用繁體中文回答，先給結論，再列出關鍵數據與依據。"""

SIDE_EFFECT_TOOLS = {"create_maintenance_ticket"}


class ToolSession(Protocol):
    """The subset of mcp.ClientSession the agent needs (lets tests inject a fake)."""

    async def list_tools(self) -> Any: ...

    async def call_tool(self, name: str, arguments: dict | None = None) -> Any: ...


@dataclass
class ToolStep:
    name: str
    arguments: dict
    result: str
    is_error: bool


@dataclass
class AgentResult:
    question: str
    model: str
    answer: str
    stop_reason: str  # "final" | "max_steps"
    steps: list[ToolStep] = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    models_used: list[str] = field(default_factory=list)

    @property
    def side_effects(self) -> list[ToolStep]:
        return [s for s in self.steps if s.name in SIDE_EFFECT_TOOLS and not s.is_error]


def mcp_tools_to_openai(tools: list[Any]) -> list[dict]:
    """Convert MCP tool descriptors into OpenAI function-calling schemas."""
    return [{
        "type": "function",
        "function": {
            "name": t.name,
            "description": (t.description or "").strip(),
            # mcp 2.x uses snake_case attributes, 1.x camelCase
            "parameters": (getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
                           or {"type": "object", "properties": {}}),
        },
    } for t in tools]


def _tool_text(result: Any) -> tuple[str, bool]:
    parts = [getattr(c, "text", "") for c in getattr(result, "content", []) or []]
    text = "\n".join(p for p in parts if p)
    is_error = bool(getattr(result, "is_error", None) or getattr(result, "isError", False))
    if not is_error and text.startswith('{"error"'):
        is_error = True  # our tools report guarded failures as JSON
    return text, is_error


Approver = Callable[[str, dict], Awaitable[bool]]


async def auto_approve(name: str, arguments: dict) -> bool:
    return True


class Agent:
    """Tool-use loop. `approve` is consulted before every side-effect tool (human-in-the-loop);
    a refusal is returned to the model as a tool error so it can revise or stop."""

    def __init__(self, llm: ChatModel, session: ToolSession, max_steps: int = 8, max_tool_chars: int = 6000,
                 approve: Approver = auto_approve):
        self.llm = llm
        self.session = session
        self.max_steps = max_steps
        self.max_tool_chars = max_tool_chars
        self.approve = approve
        self._tools: list[dict] | None = None

    async def tools(self) -> list[dict]:
        if self._tools is None:
            listed = await self.session.list_tools()
            self._tools = mcp_tools_to_openai(listed.tools)
        return self._tools

    async def run(self, question: str) -> AgentResult:
        tools = await self.tools()
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": question}]
        result = AgentResult(question, self.llm.model, "", "max_steps", models_used=[self.llm.model])
        start = time.perf_counter()
        for _ in range(self.max_steps):
            reply = await self.llm.chat(messages, tools)
            result.llm_calls += 1
            result.prompt_tokens += reply.prompt_tokens
            result.completion_tokens += reply.completion_tokens
            result.cost_usd += reply.cost_usd
            if not reply.tool_calls:
                result.answer = (reply.content or "").strip()
                result.stop_reason = "final"
                break
            messages.append({
                "role": "assistant",
                "content": reply.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments}}
                               for tc in reply.tool_calls],
            })
            for tc in reply.tool_calls:
                try:
                    args = json.loads(tc.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                    if tc.name in SIDE_EFFECT_TOOLS and not await self.approve(tc.name, args):
                        text, is_error = json.dumps({"error": "denied", "detail": "the user did not approve "
                                                     "this action; ask what to change"}), True
                    else:
                        text, is_error = _tool_text(await self.session.call_tool(tc.name, args))
                except Exception as exc:  # bad JSON from the model, unknown tool, transport error
                    args, text, is_error = {}, json.dumps({"error": "tool_call_failed", "detail": str(exc)}), True
                result.steps.append(ToolStep(tc.name, args, text[:2000], is_error))
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": text[: self.max_tool_chars]})
        result.latency_s = round(time.perf_counter() - start, 2)
        result.cost_usd = round(result.cost_usd, 6)
        return result


@asynccontextmanager
async def mcp_session(extra_env: dict[str, str] | None = None):
    """Start the MCP server as a subprocess over stdio and yield an initialised ClientSession."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {**os.environ, **(extra_env or {})}
    params = StdioServerParameters(command=sys.executable, args=["-m", "enterprise_agent.mcp_server"], env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session
