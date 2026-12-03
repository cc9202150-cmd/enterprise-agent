"""Customer-service call QA: score transcripts against a rubric with an LLM, then measure agreement with humans.

Pipeline per call:
    transcript -> mask PII (before anything leaves the machine) -> LLM with a JSON Schema response format
    -> Pydantic validation (one repair retry, then fail loudly) -> total score computed in code

The model only judges pass/fail per criterion and quotes its evidence; arithmetic stays in code.
`evaluate` compares model judgements with human labels: per-criterion agreement, Cohen's kappa,
score error, and the list of disagreements, which is what a QA team reviews to refine the rubric or prompt.

    python -m enterprise_agent.call_qa --models qwen/qwen3.5-9b anthropic/claude-haiku-5.5
    python -m enterprise_agent.call_qa --show C03 --models anthropic/claude-haiku-5.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import Settings
from .llm import ChatModel, LLMError, OpenAICompatChat

HERE = Path(__file__).parent / "callqa"
CRITERIA = ["identity_verified", "need_confirmed", "resolution_per_sop", "compliance", "closing_check"]
POINTS_PER_CRITERION = 2

# ---------------------------------------------------------------------------------------------
# PII masking
# ---------------------------------------------------------------------------------------------
_PII = [
    ("[身分證]", re.compile(r"\b[A-Z][12]\d{8}\b")),
    ("[卡號]", re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b")),
    ("[手機]", re.compile(r"\b09\d{2}-?\d{3}-?\d{3}\b")),
    ("[Email]", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
]


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace identifiers with typed placeholders. Last-3-digit checks ("末三碼 678") are kept on purpose."""
    counts: dict[str, int] = {}
    for tag, pattern in _PII:
        text, n = pattern.subn(tag, text)
        if n:
            counts[tag] = n
    return text, counts


# ---------------------------------------------------------------------------------------------
# output schema
# ---------------------------------------------------------------------------------------------
class Judgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence: str = Field(description="引用逐字稿中的關鍵句，或說明缺少什麼（先寫依據再下判斷）")
    passed: bool


class CallScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    identity_verified: Judgement
    need_confirmed: Judgement
    resolution_per_sop: Judgement
    compliance: Judgement
    closing_check: Judgement
    summary: str = Field(description="一句話總結本通電話的主要問題或優點")

    def verdicts(self) -> dict[str, bool]:
        return {c: getattr(self, c).passed for c in CRITERIA}

    @property
    def total(self) -> int:
        return POINTS_PER_CRITERION * sum(self.verdicts().values())


RESPONSE_FORMAT = {"type": "json_schema",
                   "json_schema": {"name": "call_score", "strict": True, "schema": CallScore.model_json_schema()}}


def load_rubric() -> str:
    return (HERE / "rubric.md").read_text(encoding="utf-8")


def load_calls() -> list[dict]:
    return [json.loads(line) for line in (HERE / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line]


def build_messages(rubric: str, masked_transcript: str) -> list[dict]:
    system = ("你是客服品質稽核員。依照下列評分規範，逐項判斷這通電話是否通過。"
              "每一項先在 evidence 引用逐字稿原句或指出缺少什麼，再給 passed。"
              "只依規範判斷，不要自行加嚴或放寬。只輸出符合 schema 的 JSON。\n\n" + rubric)
    return [{"role": "system", "content": system}, {"role": "user", "content": "逐字稿：\n" + masked_transcript}]


def _extract_json(text: str) -> str:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        return fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start >= 0 and end > start else text


@dataclass
class Scored:
    call_id: str
    score: CallScore
    pii_masked: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    latency_s: float = 0.0
    attempts: int = 1


async def score_call(llm: ChatModel, call: dict, rubric: str, retries: int = 1,
                     response_format: dict | None = RESPONSE_FORMAT) -> Scored:
    masked, counts = mask_pii(call["transcript"])
    messages = build_messages(rubric, masked)
    cost = latency = 0.0
    for attempt in range(1, retries + 2):
        res = await llm.chat(messages, response_format=response_format)
        cost += res.cost_usd
        latency += res.latency_s
        raw = res.content or ""
        try:
            score = CallScore.model_validate_json(_extract_json(raw))
            return Scored(call["id"], score, counts, round(cost, 6), round(latency, 2), attempt)
        except ValidationError as exc:
            if attempt > retries:
                raise LLMError(f"{llm.model}: invalid output for {call['id']} after {attempt} attempts: {exc}") from exc
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"上一個輸出不符合 schema：{exc.errors()[:3]}。請只輸出修正後的 JSON。"},
            ]
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------------------------
# agreement with human labels
# ---------------------------------------------------------------------------------------------
def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


@dataclass
class Agreement:
    model: str
    per_criterion: dict[str, dict] = field(default_factory=dict)
    score_mae: float = 0.0
    exact_score: float = 0.0
    disagreements: list[dict] = field(default_factory=list)
    cost_usd: float = 0.0
    avg_latency_s: float = 0.0
    repairs: int = 0
    errors: list[str] = field(default_factory=list)  # calls whose output never validated (excluded from metrics)
    n_calls: int = 0


def agreement(model: str, calls: list[dict], scored: list[Scored]) -> Agreement:
    by_id = {c["id"]: c for c in calls}
    ag = Agreement(model)
    for crit in CRITERIA:
        human = [by_id[s.call_id]["human"][crit] for s in scored]
        pred = [s.score.verdicts()[crit] for s in scored]
        ag.per_criterion[crit] = {"accuracy": round(sum(h == p for h, p in zip(human, pred, strict=True))
                                                    / len(scored), 3),
                                  "kappa": round(cohen_kappa(human, pred), 3)}
    errs = []
    for s in scored:
        human = by_id[s.call_id]["human"]
        errs.append(abs(s.score.total - POINTS_PER_CRITERION * sum(human.values())))
        for crit, passed in s.score.verdicts().items():
            if passed != human[crit]:
                ag.disagreements.append({"call": s.call_id, "criterion": crit, "human": human[crit], "model": passed,
                                         "evidence": getattr(s.score, crit).evidence,
                                         "note": by_id[s.call_id]["note"]})
    ag.score_mae = round(sum(errs) / len(errs), 2)
    ag.exact_score = round(sum(e == 0 for e in errs) / len(errs), 3)
    ag.cost_usd = round(sum(s.cost_usd for s in scored), 5)
    ag.avg_latency_s = round(sum(s.latency_s for s in scored) / len(scored), 2)
    ag.repairs = sum(s.attempts > 1 for s in scored)
    return ag


def table(results: list[Agreement]) -> str:
    head = "| Model | Parsed | " + " | ".join(CRITERIA) + " | Score MAE | Exact score | Cost ($) | Latency (s) |"
    rows = [head, "|---|" + "---|" * (len(CRITERIA) + 5)]
    for ag in results:
        cells = [f"{ag.per_criterion[c]['accuracy']:.0%} (κ {ag.per_criterion[c]['kappa']:.2f})" for c in CRITERIA]
        parsed = f"{ag.n_calls - len(ag.errors)}/{ag.n_calls}"
        rows.append(f"| {ag.model} | {parsed} | " + " | ".join(cells) +
                    f" | {ag.score_mae} | {ag.exact_score:.0%} | {ag.cost_usd:.4f} | {ag.avg_latency_s} |")
    return "\n".join(rows)


async def run(models: list[str], out_dir: Path, only: str | None = None) -> None:
    settings = Settings.from_env()
    rubric, calls = load_rubric(), load_calls()
    if only:
        calls = [c for c in calls if c["id"] == only]
    results, dump = [], {}
    for model in models:
        llm = OpenAICompatChat(model, settings.api_key, settings.base_url, max_tokens=1200)
        scored = []
        for call in calls:
            try:
                scored.append(await score_call(llm, call, rubric))
            except LLMError as exc:
                print(f"  ! {exc}")
        if only and scored:
            print(json.dumps(scored[0].score.model_dump(), ensure_ascii=False, indent=2))
            print(f"total {scored[0].score.total}/10, masked {scored[0].pii_masked}, ${scored[0].cost_usd}")
            continue
        ag = agreement(model, calls, scored)
        ag.errors = [c["id"] for c in calls if c["id"] not in {s.call_id for s in scored}]
        ag.n_calls = len(calls)
        results.append(ag)
        dump[model] = {"agreement": ag.__dict__,
                       "calls": [{"id": s.call_id, "total": s.score.total, "attempts": s.attempts,
                                  "pii_masked": s.pii_masked, "score": s.score.model_dump()} for s in scored]}
        print(f"== {model}: MAE {ag.score_mae}, {len(ag.disagreements)} disagreements, ${ag.cost_usd}", flush=True)
    if results:
        out = out_dir / f"call_qa_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n" + table(results) + f"\n\n-> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["qwen/qwen3.5-9b", "anthropic/claude-haiku-5.5"])
    parser.add_argument("--show", help="score a single call id and print the full judgement")
    parser.add_argument("--out", default="results")
    parser.add_argument("--report", help="print the table of a saved result file instead of calling models")
    args = parser.parse_args()
    if args.report:
        saved = json.loads(Path(args.report).read_text(encoding="utf-8"))
        results = []
        for v in saved.values():
            ag = Agreement(**v["agreement"])
            ag.n_calls = ag.n_calls or len(v["calls"]) + len(ag.errors)
            results.append(ag)
        print(table(results))
        return
    asyncio.run(run(args.models, Path(args.out), args.show))


if __name__ == "__main__":
    main()
