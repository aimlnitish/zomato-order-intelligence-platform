"""Focused offline tests for Part D Task 3 retrieval logic."""

import numpy as np

from scripts.partD_retrieval_evaluation import (
    bm25_retrieve,
    measure,
    rank_or_miss,
    rrf_retrieve,
    tokenize,
)


def test_bm25_tokenizer_and_positive_score_filter():
    assert tokenize("UPI: 4,500 rupee order!") == ["upi", "4", "500", "rupee", "order"]
    ranked = bm25_retrieve(
        ["apple banana", "unrelated text", "another unrelated record"],
        ["A", "B", "C"],
        "apple",
    )
    assert ranked == ["A"]


def test_rrf_uses_rank_one_and_k_60_with_deterministic_ties():
    ranked = rrf_retrieve(["A", "B"], ["B", "A"])
    expected = sorted(
        [(1 / 61 + 1 / 62, "A"), (1 / 61 + 1 / 62, "B")],
        key=lambda pair: (-pair[0], pair[1]),
    )
    assert ranked == [doc_id for _, doc_id in expected]


def test_rank_and_metrics_treat_misses_as_zero_reciprocal_rank():
    assert rank_or_miss(["A", "B", "C"], "B") == 2
    assert rank_or_miss(["A", "B", "C"], "Z") == "miss"
    rows = [{"dense": 1}, {"dense": 4}, {"dense": "miss"}, {"dense": 2}]
    result = measure(rows, "dense")
    assert result["hit_at_3"] == 0.5
    assert result["mrr"] == (1 + 0.25 + 0 + 0.5) / 4


def test_positive_bm25_scores_are_not_fabricated_for_empty_query():
    scores = bm25_retrieve(["alpha beta", "gamma delta"], ["A", "B"], "unknown")
    assert scores == []
