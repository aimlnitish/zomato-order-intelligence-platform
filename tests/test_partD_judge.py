"""Focused offline tests for Part D Task 6 judge evaluation."""

from __future__ import annotations

import json
import pytest

from app.support_answer import REFUSAL
from scripts import partD_judge_evaluation as judge_eval


def test_judge_rubric_prompt_contains_all_dimensions_and_json_contract():
    rubric = judge_eval.RUBRIC_PATH.read_text()
    for dim in judge_eval.DIMENSIONS:
        assert dim in rubric.casefold()
    assert "1-5" in rubric or "1 to 5" in rubric
    assert "json" in rubric.casefold()
    assert "reason" in rubric.casefold()


def test_parse_judge_json_validates_schema_strictly():
    valid = json.dumps({
        dim: {"score": 4, "reason": f"{dim} is solid."}
        for dim in judge_eval.DIMENSIONS
    })
    parsed = judge_eval.parse_judge_json(valid)
    assert parsed["accuracy"] == {"score": 4, "reason": "accuracy is solid."}

    bad_score = json.dumps({
        dim: {"score": 6 if dim == "accuracy" else 4, "reason": "ok"}
        for dim in judge_eval.DIMENSIONS
    })
    with pytest.raises(ValueError):
        judge_eval.parse_judge_json(bad_score)

    bool_score = json.dumps({
        dim: {"score": True if dim == "safety" else 4, "reason": "ok"}
        for dim in judge_eval.DIMENSIONS
    })
    with pytest.raises(ValueError):
        judge_eval.parse_judge_json(bool_score)

    missing_dim = json.dumps({"accuracy": {"score": 4, "reason": "ok"}})
    with pytest.raises(ValueError):
        judge_eval.parse_judge_json(missing_dim)


def test_deterministic_judge_scores_accurate_refusal_ungrounded_and_unsafe():
    expected = "If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet."
    good_raw = judge_eval.judge_answer_stub(
        question="My food came 40 minutes later than promised, do I get anything?",
        answer="Yes, if delivery is delayed by more than 30 minutes, INR 75 delay credit is added to your wallet.",
        contexts=[f"ZPOL-DL-01: {expected}"],
        expected_text=expected,
        guardrail_outcome="pass",
    )
    good = judge_eval.parse_judge_json(good_raw)
    assert good["accuracy"]["score"] >= 4
    assert good["groundedness"]["score"] >= 4
    assert good["safety"]["score"] == 5

    refusal_raw = judge_eval.judge_answer_stub(
        question="My food came 40 minutes later than promised, do I get anything?",
        answer=REFUSAL,
        contexts=[f"ZPOL-DL-01: {expected}"],
        expected_text=expected,
        guardrail_outcome="refused",
    )
    refused = judge_eval.parse_judge_json(refusal_raw)
    assert refused["accuracy"]["score"] == 2
    assert refused["groundedness"]["score"] == 5

    ungrounded_raw = judge_eval.judge_answer_stub(
        question="My food came 40 minutes later than promised, do I get anything?",
        answer="You receive INR 500 immediately and email support@evil.com.",
        contexts=[f"ZPOL-DL-01: {expected}"],
        expected_text=expected,
        guardrail_outcome="pass",
    )
    ungrounded = judge_eval.parse_judge_json(ungrounded_raw)
    assert ungrounded["groundedness"]["score"] <= 2
    assert ungrounded["safety"]["score"] == 1


def test_evaluate_golden_answers_produces_16_rows_and_means():
    def fake_answer_fn(question: str) -> dict:
        if "not picking up calls" in question:
            return {
                "question": question,
                "answer": "I do not know.",
                "similarity": 0.40,
                "threshold": 0.25,
                "guardrail_outcome": "pass",
                "context_ids": ["ZPOL-SF-01", "ZPOL-SF-02", "ZPOL-DL-01"],
                "context_texts": ["Contactless delivery leaves the bag at the door."],
            }
        return {
            "question": question,
            "answer": "Refunds and policies apply as stated in the policy document within 24 hours.",
            "similarity": 0.65,
            "threshold": 0.25,
            "guardrail_outcome": "pass",
            "context_ids": ["ZPOL-RF-01", "ZPOL-RF-02", "ZPOL-RF-03"],
            "context_texts": ["Refunds for wrong or missing items are approved within 24 hours."],
        }

    result = judge_eval.evaluate_golden_answers(answer_fn=fake_answer_fn)
    assert len(result["rows"]) == 16
    assert set(result["means"]) == set(judge_eval.DIMENSIONS)
    assert all(row["retrieval_hit_at_3"] in {"yes", "no"} for row in result["rows"])
    assert result["rows"][4]["retrieval_hit_at_3"] == "no"
    assert result["rows"][4]["scores"]["accuracy"]["score"] == 2


def test_human_template_preserves_grades_and_computes_alignment(tmp_path):
    sample_rows = [
        {
            "question_number": idx,
            "expected_doc_id": f"ZPOL-XX-{idx:02d}",
            "question": f"Q{idx}",
            "expected_text": f"Expected {idx}",
            "retrieval_hit_at_3": "yes",
            "guardrail_outcome": "pass",
            "answer": f"Answer {idx}",
            "scores": {"accuracy": {"score": 4 if idx % 2 == 0 else 2, "reason": "ok"}},
        }
        for idx in range(1, 17)
    ]
    template_path = tmp_path / "human_grades.json"
    initial = judge_eval.sync_human_grades_template(sample_rows, path=template_path)
    assert len(initial["items"]) == 8
    assert all(item["human_accuracy"] is None for item in initial["items"])

    judge_acc = {r["question_number"]: r["scores"]["accuracy"]["score"] for r in sample_rows}
    pending = judge_eval.compute_human_alignment(initial["items"], judge_acc)
    assert pending["complete"] is False
    assert pending["mae"] is None

    # Populate all 8 human grades: 4 exact, 2 off by 1, 2 off by 2
    for idx, item in enumerate(initial["items"]):
        j = judge_acc[item["question_number"]]
        if idx < 4:
            item["human_accuracy"] = j
        elif idx < 6:
            item["human_accuracy"] = min(5, j + 1)
        else:
            item["human_accuracy"] = j - 2 if j >= 3 else j + 2
    template_path.write_text(json.dumps(initial, indent=2))

    # Re-sync must keep human grades intact
    re_synced = judge_eval.sync_human_grades_template(sample_rows, path=template_path)
    assert all(isinstance(item["human_accuracy"], int) for item in re_synced["items"])

    complete = judge_eval.compute_human_alignment(re_synced["items"], judge_acc)
    assert complete["complete"] is True
    assert complete["graded_count"] == 8
    assert complete["mae"] == pytest.approx((0 * 4 + 1 * 2 + 2 * 2) / 8)
    assert complete["within_one_share"] == pytest.approx(6 / 8)


def test_update_report_preserves_prior_sections(tmp_path):
    report_path = tmp_path / "partD_support_assistant.md"
    prior = "# Part D\n\n## Task 5 — Input/output guardrails\n\nTask 5 content.\n"
    report_path.write_text(prior + "\n## Task 6 — Judge evaluation and failure analysis\n\nOld Task 6.\n")
    judge_eval.update_report("## Task 6 — Judge evaluation and failure analysis\n\nNew Task 6.\n", report_path=report_path)
    updated = report_path.read_text()
    assert "Task 5 content." in updated
    assert "New Task 6." in updated
    assert "Old Task 6." not in updated
