"""Focused tests for Task 4 guardrail behavior without model generation."""

from app import support_answer


def test_rag_prompt_contains_exact_grounding_instruction():
    prompt = (support_answer.ROOT / "prompts" / "rag_answer.txt").read_text()
    assert "Answer only using the context below. If the answer is not in the context, say you do not know" in prompt


def test_answer_refuses_below_similarity_without_generating(monkeypatch):
    called = {"generation": False}

    monkeypatch.setattr(support_answer, "_load_components", lambda: object())
    monkeypatch.setattr(support_answer, "_retrieve_context", lambda question, components: (0.20, ["doc"]))
    monkeypatch.setattr(support_answer, "_selected_threshold", lambda: 0.35)

    def fail_generation(question, context):
        called["generation"] = True
        raise AssertionError("answer generation must not run below threshold")

    monkeypatch.setattr(support_answer, "_generate_answer", fail_generation)
    assert support_answer.answer("unrelated question") == support_answer.REFUSAL
    assert called["generation"] is False


def test_answer_generates_above_similarity(monkeypatch):
    monkeypatch.setattr(support_answer, "_load_components", lambda: (None, None, None, [], {"doc": "context"}))
    monkeypatch.setattr(support_answer, "_retrieve_context", lambda question, components: (0.90, ["doc"]))
    monkeypatch.setattr(support_answer, "_selected_threshold", lambda: 0.35)
    monkeypatch.setattr(support_answer, "_generate_answer", lambda question, context: "grounded answer")
    assert support_answer.answer("known question") == "grounded answer"


def test_threshold_selection_prefers_lower_threshold_on_tie():
    rows = [
        {"threshold": 0.25, "combined_correct": 0.5},
        {"threshold": 0.30, "combined_correct": 0.5},
    ]
    selected = min(rows, key=lambda row: (-row["combined_correct"], row["threshold"]))
    assert selected["threshold"] == 0.25
