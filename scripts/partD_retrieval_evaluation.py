"""Task 3 retrieval strategies and golden-set measurement."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partD_build_index import CHROMA_DIR, COLLECTION_NAME, MODEL_NAME  # noqa: E402

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TOP_K = 10


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_golden(path: Path = ROOT / "data" / "golden_set.json") -> list[dict[str, str]]:
    golden = json.loads(path.read_text())
    if len(golden) != 16 or any(set(row) != {"question", "expected_doc_id"} for row in golden):
        raise ValueError("golden_set.json must contain 16 question/expected_doc_id records")
    return golden


def load_collection(persist_dir: Path = CHROMA_DIR) -> tuple[Any, list[str], list[str], list[dict[str, str]]]:
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])
    ids = [metadata["doc_id"] for metadata in data["metadatas"]]
    documents = data["documents"]
    metadatas = data["metadatas"]
    assert collection.count() == 18
    assert len(set(ids)) == 18
    return collection, ids, documents, metadatas


def dense_retrieve(collection: Any, query_embedding: list[float], top_k: int = TOP_K) -> list[str]:
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return result["metadatas"][0][0:top_k] and [metadata["doc_id"] for metadata in result["metadatas"][0][:top_k]]


def bm25_scores(corpus: list[str], query: str) -> np.ndarray:
    bm25 = BM25Okapi([tokenize(text) for text in corpus])
    return np.asarray(bm25.get_scores(tokenize(query)), dtype=float)


def bm25_retrieve(corpus: list[str], doc_ids: list[str], query: str, top_k: int = TOP_K) -> list[str]:
    scores = bm25_scores(corpus, query)
    ranked = [(float(score), doc_id) for score, doc_id in zip(scores, doc_ids) if score > 0]
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in ranked[:top_k]]


def rrf_retrieve(dense_ids: list[str], bm25_ids: list[str], top_k: int = TOP_K, k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = {}
    for rank, doc_id in enumerate(dense_ids[:top_k], start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    for rank, doc_id in enumerate(bm25_ids[:top_k], start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]]


def rerank_hybrid(
    hybrid_ids: list[str],
    corpus_by_id: dict[str, str],
    query: str,
    cross_encoder: Any,
    top_k: int = TOP_K,
) -> list[str]:
    candidates = hybrid_ids[:top_k]
    pairs = [[query, corpus_by_id[doc_id]] for doc_id in candidates]
    scores = np.asarray(cross_encoder.predict(pairs, show_progress_bar=False), dtype=float)
    ranked = sorted(zip(scores.tolist(), candidates), key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in ranked[:top_k]]


def rank_or_miss(ranked_ids: list[str], expected_id: str) -> int | str:
    try:
        return ranked_ids.index(expected_id) + 1
    except ValueError:
        return "miss"


def measure(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    ranks = [row[key] for row in rows]
    hits = [rank for rank in ranks if isinstance(rank, int)]
    return {
        "hit_at_3": sum(rank <= 3 for rank in hits) / len(rows),
        "mrr": sum(1.0 / rank for rank in hits) / len(rows),
    }


def update_report(rows: list[dict[str, Any]], metrics: dict[str, dict[str, float]]) -> None:
    report_path = ROOT / "reports" / "partD_support_assistant.md"
    existing = report_path.read_text()
    marker = "## Task 3 — Retrieval strategies and measurement"
    prefix = existing.split(marker, 1)[0].rstrip()
    table = [
        "| Question | Expected document | Dense rank | BM25 rank | RRF rank | Cross-encoder rank |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows, start=1):
        table.append(
            f"| {index} | {row['expected_doc_id']} | {row['dense']} | {row['bm25']} | {row['rrf']} | {row['cross_encoder']} |"
        )
    metric_table = [
        "| Retriever | Hit Rate@3 | MRR |",
        "|---|---:|---:|",
    ]
    for name, values in metrics.items():
        metric_table.append(f"| {name} | {values['hit_at_3']:.6f} | {values['mrr']:.6f} |")
    failures = [row for row in rows if any(row[name] == "miss" or (isinstance(row[name], int) and row[name] > 3) for name in ("dense", "bm25", "rrf", "cross_encoder"))]
    analyses = []
    for row in failures[:2]:
        analyses.append(
            f"- Query {row['question_number']} expects `{row['expected_doc_id']}`. Its measured ranks were dense `{row['dense']}`, BM25 `{row['bm25']}`, RRF `{row['rrf']}`, and cross-encoder `{row['cross_encoder']}`. The likely cause is lexical mismatch or a broad semantic phrase; the measured retrievers that brought it into the top three should be preferred, otherwise the query should use the document's policy term or ID alias."
        )
    section = f"""{marker}

The four retrievers were evaluated on all 16 records in `data/golden_set.json`. Dense retrieval reused the persisted Task 2 Chroma collection and normalized `all-MiniLM-L6-v2` query embeddings. BM25 used `re.findall(r"[a-z0-9]+", text.lower())` and returned only positive-score documents. RRF fused the dense and BM25 top 10 with `1/(60+rank)`. The cross-encoder reranked only the hybrid top 10 using `{CROSS_ENCODER_MODEL}`.

### Expected-document ranks

{chr(10).join(table)}

`miss` means the expected document was absent from that retriever's returned list. Hit Rate@3 counts ranks 1–3 divided by all 16 questions. MRR assigns reciprocal rank to a hit and zero to a miss, then averages over all 16 questions.

### Aggregate results

{chr(10).join(metric_table)}

### Failure analysis

{chr(10).join(analyses)}

This section covers Task 3 only; RAG, thresholding, guardrails, and judging remain pending.
"""
    report_path.write_text(prefix + "\n\n" + section)


def main() -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    collection, doc_ids, corpus, _ = load_collection()
    golden = load_golden()
    embedder = SentenceTransformer(MODEL_NAME)
    query_embeddings = embedder.encode(
        [row["question"] for row in golden], normalize_embeddings=True, convert_to_numpy=True
    )
    corpus_by_id = dict(zip(doc_ids, corpus))
    bm25_model = BM25Okapi([tokenize(text) for text in corpus])
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512)
    rows = []
    for index, (item, embedding) in enumerate(zip(golden, query_embeddings), start=1):
        dense_ids = dense_retrieve(collection, embedding.tolist())
        scores = np.asarray(bm25_model.get_scores(tokenize(item["question"])), dtype=float)
        bm25_ranked = sorted(
            [(float(score), doc_id) for score, doc_id in zip(scores, doc_ids) if score > 0],
            key=lambda pair: (-pair[0], pair[1]),
        )
        bm25_ids = [doc_id for _, doc_id in bm25_ranked[:TOP_K]]
        rrf_ids = rrf_retrieve(dense_ids, bm25_ids)
        cross_ids = rerank_hybrid(rrf_ids, corpus_by_id, item["question"], cross_encoder)
        rows.append({
            "question_number": index,
            "expected_doc_id": item["expected_doc_id"],
            "dense": rank_or_miss(dense_ids, item["expected_doc_id"]),
            "bm25": rank_or_miss(bm25_ids, item["expected_doc_id"]),
            "rrf": rank_or_miss(rrf_ids, item["expected_doc_id"]),
            "cross_encoder": rank_or_miss(cross_ids, item["expected_doc_id"]),
        })
    del cross_encoder, embedder, bm25_model
    metrics = {name: measure(rows, name) for name in ("dense", "bm25", "rrf", "cross_encoder")}
    update_report(rows, metrics)
    print(json.dumps({"rows": rows, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
