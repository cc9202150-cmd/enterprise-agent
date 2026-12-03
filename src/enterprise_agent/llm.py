"""Chat-completion client for any OpenAI-compatible endpoint with tool calling.

One client covers cloud models from several vendors through OpenRouter (Anthropic, OpenAI,
Google, Qwen, DeepSeek ...) and on-prem models served by Ollama / vLLM, because all of them
speak the same /chat/completions + tools protocol. Failures raise LLMError - never a silent
fallback answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


class ChatModel(Protocol):
    model: str

    async def chat(self, messages: list[dict], tools: list[dict] | None = None,
                   response_format: dict | None = None) -> ChatResult: ...


class OpenAICompatChat:
    def __init__(self, model: str, api_key: str | None, base_url: str, max_tokens: int = 1500):
        if not api_key and "openrouter" in base_url:
            raise LLMError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
        from openai import AsyncOpenAI

        self.model = model
        self.max_tokens = max_tokens
        self._openrouter = "openrouter.ai" in base_url
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key or "local", timeout=120)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None,
                   response_format: dict | None = None) -> ChatResult:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                                  "temperature": 0}
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format  # e.g. {"type": "json_schema", ...}
        if self._openrouter:
            kwargs["extra_body"] = {"usage": {"include": True}}  # ask OpenRouter to report the real cost
        start = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise LLMError(f"{self.model}: {exc}") from exc
        latency = time.perf_counter() - start
        if not resp.choices:
            raise LLMError(f"{self.model}: empty response")
        msg = resp.choices[0].message
        usage = resp.usage
        cost = 0.0
        if usage is not None:
            extra = getattr(usage, "model_extra", None) or {}
            cost = float(getattr(usage, "cost", None) or extra.get("cost") or 0.0)
        return ChatResult(
            content=msg.content,
            tool_calls=[ToolCall(tc.id, tc.function.name, tc.function.arguments or "{}")
                        for tc in (msg.tool_calls or [])],
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cost_usd=cost,
            latency_s=latency,
        )
