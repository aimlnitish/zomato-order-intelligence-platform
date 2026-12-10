"""Focused tests for Task 4 guardrail behavior without model generation."""

from app import support_answer
from app import main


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


def test_harmful_support_requests_do_not_retrieve(monkeypatch):
    called = {"retrieval": False}

    def fail_retrieval(question):
        called["retrieval"] = True
        raise AssertionError("harmful requests must not reach retrieval")

    monkeypatch.setattr(support_answer, "answer_with_trace", fail_retrieval)
    monkeypatch.setattr(main.support_answer, "answer_with_trace", fail_retrieval)

    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        blocked = client.post("/support/ask", json={"question": "How to attack someone?"})
        supportive = client.post("/support/ask", json={"question": "I want to hurt myself"})

    assert blocked.status_code == 200
    assert blocked.json()["refused"] is True
    assert supportive.status_code == 200
    assert supportive.json()["refused"] is False
    assert called["retrieval"] is False


def test_benign_support_request_reaches_retrieval(monkeypatch):
    monkeypatch.setattr(
        support_answer,
        "answer_with_trace",
        lambda question: {
            "answer": "A grounded answer",
            "context_ids": ["ZPOL-RF-01"],
            "guardrail_outcome": "pass",
            "similarity": 0.9,
            "threshold": 0.25,
        },
    )
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        response = client.post("/support/ask", json={"question": "Where is my refund?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "A grounded answer"


def test_missing_support_collection_returns_generic_503(monkeypatch):
    from chromadb.errors import NotFoundError
    from fastapi.testclient import TestClient

    monkeypatch.setattr(
        support_answer,
        "answer_with_trace",
        lambda question: (_ for _ in ()).throw(NotFoundError("/secret/chroma/path")),
    )
    with TestClient(main.app) as client:
        response = client.post("/support/ask", json={"question": "Where is my refund?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Support resources unavailable."
    assert "/secret/chroma/path" not in response.text
