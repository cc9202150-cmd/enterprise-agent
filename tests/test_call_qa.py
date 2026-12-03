"""Call QA: PII masking, schema validation + repair, and agreement metrics - all offline."""

import asyncio
import json

import pytest
from conftest import ScriptedLLM, final

from enterprise_agent.call_qa import (
    CRITERIA,
    RESPONSE_FORMAT,
    CallScore,
    Scored,
    agreement,
    cohen_kappa,
    load_calls,
    load_rubric,
    mask_pii,
    score_call,
)
from enterprise_agent.llm import LLMError


def score_json(**fails) -> str:
    body = {c: {"evidence": "引用", "passed": not fails.get(c, False)} for c in CRITERIA}
    return json.dumps(body | {"summary": "ok"}, ensure_ascii=False)


def test_dataset_is_consistent():
    calls = load_calls()
    assert len(calls) == 16 and len({c["id"] for c in calls}) == 16
    assert all(set(c["human"]) == set(CRITERIA) for c in calls)
    for crit in CRITERIA:  # every criterion has both outcomes, otherwise agreement is meaningless
        assert {c["human"][crit] for c in calls} == {True, False}
    assert "resolution_per_sop" in load_rubric()


@pytest.mark.parametrize("text,tag", [
    ("身分證字號 A123456789。", "[身分證]"),
    ("卡號是 4111 1111 1111 1111。", "[卡號]"),
    ("簡訊傳到 0912-345-678 可以嗎", "[手機]"),
    ("寄到 wang.dm@example.com", "[Email]"),
])
def test_mask_pii(text, tag):
    masked, counts = mask_pii(text)
    assert tag in masked and counts == {tag: 1}


def test_mask_keeps_last_three_digits_check():
    masked, counts = mask_pii("王大明，末三碼 678。")
    assert masked == "王大明，末三碼 678。" and counts == {}


def test_every_planted_identifier_is_masked():
    calls = {c["id"]: c for c in load_calls()}
    for cid in ("C05", "C12", "C14"):
        masked, counts = mask_pii(calls[cid]["transcript"])
        assert counts, cid
        assert "A123456789" not in masked and "4111" not in masked and "0912" not in masked


def test_total_is_computed_in_code():
    s = CallScore.model_validate_json(score_json(compliance=True, closing_check=True))
    assert s.total == 6


def test_schema_is_strict():
    schema = RESPONSE_FORMAT["json_schema"]["schema"]
    assert schema["additionalProperties"] is False and set(CRITERIA) <= set(schema["required"])


def test_score_call_sends_masked_text_and_schema():
    llm = ScriptedLLM([final(score_json())])
    call = next(c for c in load_calls() if c["id"] == "C05")
    out = asyncio.run(score_call(llm, call, "rubric"))
    sent = llm.seen[0][1]["content"]
    assert "A123456789" not in sent and "[身分證]" in sent
    assert llm.response_formats[0] == RESPONSE_FORMAT
    assert out.attempts == 1 and out.pii_masked == {"[身分證]": 1}


def test_invalid_output_is_repaired_once():
    llm = ScriptedLLM([final("```json\n{\"summary\": \"missing fields\"}\n```"), final(score_json())])
    out = asyncio.run(score_call(llm, load_calls()[0], "rubric"))
    assert out.attempts == 2 and "不符合 schema" in llm.seen[1][-1]["content"]


def test_invalid_output_fails_loudly():
    llm = ScriptedLLM([final("not json"), final("still not json")])
    with pytest.raises(LLMError):
        asyncio.run(score_call(llm, load_calls()[0], "rubric"))


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_agreement_reports_disagreements():
    calls = load_calls()[:2]  # C01 all pass; C02 fails resolution + closing
    scored = [Scored("C01", CallScore.model_validate_json(score_json())),
              Scored("C02", CallScore.model_validate_json(score_json(resolution_per_sop=True)))]
    ag = agreement("m", calls, scored)
    assert ag.per_criterion["resolution_per_sop"]["accuracy"] == 1.0
    assert ag.per_criterion["closing_check"]["accuracy"] == 0.5
    assert [(d["call"], d["criterion"]) for d in ag.disagreements] == [("C02", "closing_check")]
    assert ag.score_mae == 1.0  # C02: model 8 vs human 6
