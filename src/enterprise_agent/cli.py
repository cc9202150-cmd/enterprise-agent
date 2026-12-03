"""Command line.

    agent tools                                   # list the MCP tools
    agent ask "L3 上週良率多少？"                   # cascade routing (default)
    agent ask "..." --strategy fixed-strong
    agent ask "..." --model qwen/qwen3.5-9b       # force one model
    agent ask "..." --local                       # use LOCAL_BASE_URL / LOCAL_MODEL (e.g. Ollama)
"""

from __future__ import annotations

import argparse
import asyncio
import json

from .agent import mcp_session
from .config import Settings
from .llm import OpenAICompatChat
from .router import Router, classify


async def ask_user(name: str, arguments: dict) -> bool:
    """Human-in-the-loop confirmation for side-effect tools."""
    print()
    print(f"⚠️  The agent wants to call {name}:")
    for k, v in arguments.items():
        print(f"    {k}: {v}")
    reply = await asyncio.to_thread(input, "Approve? [y/N] ")
    return reply.strip().lower() in ("y", "yes")


def build_router(settings: Settings, session, strategy: str, model: str | None = None,
                 local: bool = False) -> Router:
    if local:
        if not (settings.local_base_url and settings.local_model):
            raise SystemExit("set LOCAL_BASE_URL and LOCAL_MODEL (e.g. http://localhost:11434/v1, qwen3.5:9b)")
        llm = OpenAICompatChat(settings.local_model, None, settings.local_base_url)
        return Router(llm, llm, session, "fixed-cheap", settings.max_steps)
    if model:
        llm = OpenAICompatChat(model, settings.api_key, settings.base_url)
        return Router(llm, llm, session, "fixed-cheap", settings.max_steps)
    cheap = OpenAICompatChat(settings.cheap_model, settings.api_key, settings.base_url)
    strong = OpenAICompatChat(settings.strong_model, settings.api_key, settings.base_url)
    return Router(cheap, strong, session, strategy, settings.max_steps)


async def _tools() -> None:
    async with mcp_session() as session:
        for t in (await session.list_tools()).tools:
            print(f"- {t.name}: {(t.description or '').strip().splitlines()[0]}")


async def _ask(args) -> None:
    settings = Settings.from_env()
    async with mcp_session() as session:
        router = build_router(settings, session, args.strategy, args.model, args.local)
        if not args.yes:
            router.approve = ask_user
        if not args.model and not args.local:
            print(f"[route: {classify(args.question)} | strategy: {args.strategy}]")
        result = await router.run(args.question)
    for i, s in enumerate(result.steps, 1):
        flag = " ✗" if s.is_error else ""
        print(f"  {i}. {s.name}({json.dumps(s.arguments, ensure_ascii=False)[:160]}){flag}")
    print("\n" + result.answer)
    print(f"\n[{' → '.join(result.models_used)} | {result.llm_calls} LLM calls | "
          f"{result.prompt_tokens}+{result.completion_tokens} tokens | ${result.cost_usd:.5f} | {result.latency_s}s]")


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tools")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--strategy", default="cascade", choices=["cascade", "rules", "fixed-cheap", "fixed-strong"])
    ask.add_argument("--model", default=None)
    ask.add_argument("--local", action="store_true")
    ask.add_argument("--yes", action="store_true", help="auto-approve side-effect tools (no confirmation)")
    args = parser.parse_args()
    asyncio.run(_tools() if args.cmd == "tools" else _ask(args))


if __name__ == "__main__":
    main()
