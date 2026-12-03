"""Cost-aware model routing.

Strategies
  fixed    always use one model
  rules    a cheap keyword/length classifier sends simple lookups to the cheap model and
           multi-step / analytical requests to the strong model
  cascade  'rules', plus: if the cheap model fails (no final answer, or its last tool calls
           errored) the question is retried on the strong model - but only when the cheap run
           caused no side effect (a ticket already created cannot be "retried away")
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .agent import Agent, AgentResult, Approver, ToolSession, auto_approve
from .llm import ChatModel

COMPLEX_HINTS = re.compile(
    r"原因|為什麼|分析|建議|比較|趨勢|並且|然後|同時|開立|開單|工單|處置|怎麼處理"
    r"|評估|規劃|why|analy|compare|and then",
    re.IGNORECASE,
)


def classify(question: str) -> str:
    """'simple' for single-fact lookups, 'complex' for multi-step or analytical requests."""
    if COMPLEX_HINTS.search(question) or len(question) > 60:
        return "complex"
    return "simple"


def failed(result: AgentResult) -> bool:
    """Cheap, model-free signals that an answer should not be trusted."""
    if result.stop_reason != "final" or not result.answer:
        return True
    if not any(not s.is_error for s in result.steps):
        return True  # ungrounded: answered without a single successful tool call (eval: qwen invented data)
    return result.steps[-1].is_error


@dataclass
class Router:
    cheap: ChatModel
    strong: ChatModel
    session: ToolSession
    strategy: str = "cascade"  # fixed-cheap | fixed-strong | rules | cascade
    max_steps: int = 8
    approve: Approver = auto_approve

    def _agent(self, llm: ChatModel) -> Agent:
        return Agent(llm, self.session, self.max_steps, approve=self.approve)

    async def run(self, question: str) -> AgentResult:
        if self.strategy == "fixed-cheap":
            return await self._agent(self.cheap).run(question)
        if self.strategy == "fixed-strong":
            return await self._agent(self.strong).run(question)

        route = classify(question)
        first = await self._agent(self.strong if route == "complex" else self.cheap).run(question)
        if self.strategy == "rules" or route == "complex" or not failed(first) or first.side_effects:
            return first

        second = await self._agent(self.strong).run(question)  # escalate
        second.cost_usd = round(second.cost_usd + first.cost_usd, 6)
        second.prompt_tokens += first.prompt_tokens
        second.completion_tokens += first.completion_tokens
        second.llm_calls += first.llm_calls
        second.latency_s = round(second.latency_s + first.latency_s, 2)
        second.models_used = first.models_used + second.models_used
        second.steps = first.steps + second.steps
        return second
