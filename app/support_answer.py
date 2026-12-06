"""Task 4 grounded answers with a dense-cosine similarity guardrail."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from scripts.partD_build_index import CHROMA_DIR, COLLECTION_NAME, MODEL_NAME
from scripts.partD_retrieval_evaluation import (
    CROSS_ENCODER_MODEL,
    TOP_K,
    load_collection,
    rrf_retrieve,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "I don't have information about that. Please contact support."
ANSWER_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


@lru_cache(maxsize=1)
def _load_dense_components() -> tuple[Any, Any]:
    from sentence_transformers import SentenceTransformer

    collection, _, _, _ = load_collection()
    return collection, SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def _load_components() -> tuple[Any, Any, Any, list[str], dict[str, str]]:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    collection, doc_ids, corpus, _ = load_collection()
    embedder = SentenceTransformer(MODEL_NAME)
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512)
    corpus_by_id = dict(zip(doc_ids, corpus))
    return collection, embedder, cross_encoder, doc_ids, corpus_by_id


@lru_cache(maxsize=1)
def _load_answer_model() -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ANSWER_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(ANSWER_MODEL_NAME)
    model.eval()
    return tokenizer, model


def dense_similarity(question: str, collection: Any, embedder: Any) -> tuple[float, list[str], list[str]]:
    query_embedding = np.asarray(
        embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
    )
    result = collection.query(query_embeddings=[query_embedding.tolist()], n_results=TOP_K)
    distances = np.asarray(result["distances"][0], dtype=float)
    similarities = 1.0 - distances
    ids = [metadata["doc_id"] for metadata in result["metadatas"][0]]
    texts = result["documents"][0]
    return float(similarities[0]), ids, texts


def _retrieve_context(question: str, components: tuple[Any, Any, Any, list[str], dict[str, str]]) -> tuple[float, list[str]]:
    collection, embedder, cross_encoder, doc_ids, corpus_by_id = components
    similarity, dense_ids, _ = dense_similarity(question, collection, embedder)
    data = collection.get(include=["documents"])
    corpus = data["documents"]
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([tokenize(text) for text in corpus])
    scores = np.asarray(bm25.get_scores(tokenize(question)), dtype=float)
    bm25_pairs = sorted(
        [(float(score), doc_id) for score, doc_id in zip(scores, doc_ids) if score > 0],
        key=lambda pair: (-pair[0], pair[1]),
    )
    bm25_ids = [doc_id for _, doc_id in bm25_pairs[:TOP_K]]
    hybrid_ids = rrf_retrieve(dense_ids, bm25_ids)
    pairs = [[question, corpus_by_id[doc_id]] for doc_id in hybrid_ids]
    cross_scores = np.asarray(cross_encoder.predict(pairs, show_progress_bar=False), dtype=float)
    ranked = sorted(zip(cross_scores.tolist(), hybrid_ids), key=lambda pair: (-pair[0], pair[1]))
    return similarity, [doc_id for _, doc_id in ranked[:3]]


def _generate_answer(question: str, context: list[str]) -> str:
    from transformers import PreTrainedTokenizerBase

    tokenizer, model = _load_answer_model()
    template = (ROOT / "prompts" / "rag_answer.txt").read_text()
    prompt = template.format(context="\n".join(context), question=question)
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    input_length = inputs["input_ids"].shape[-1]
    generated = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(generated[0][input_length:], skip_special_tokens=True).strip()


def answer_with_trace(question: str) -> dict[str, Any]:
    """Return a grounded answer or refusal together with retrieval/guardrail trace."""
    if not isinstance(question, str) or not question.strip():
        return {
            "question": question,
            "answer": REFUSAL,
            "similarity": 0.0,
            "threshold": None,
            "guardrail_outcome": "refused",
            "context_ids": [],
            "context_texts": [],
        }
    components = _load_components()
    similarity, context_ids = _retrieve_context(question, components)
    threshold = _selected_threshold()
    if similarity < threshold:
        return {
            "question": question,
            "answer": REFUSAL,
            "similarity": float(similarity),
            "threshold": float(threshold),
            "guardrail_outcome": "refused",
            "context_ids": list(context_ids),
            "context_texts": [],
        }
    corpus_by_id = components[4]
    context_texts = [corpus_by_id[doc_id] for doc_id in context_ids]
    generated = _generate_answer(question, context_texts)
    return {
        "question": question,
        "answer": generated,
        "similarity": float(similarity),
        "threshold": float(threshold),
        "guardrail_outcome": "pass",
        "context_ids": list(context_ids),
        "context_texts": context_texts,
    }


def answer(question: str) -> str:
    """Return a grounded answer or the exact low-similarity refusal."""
    return str(answer_with_trace(question)["answer"])


@lru_cache(maxsize=1)
def _selected_threshold() -> float:
    return float(evaluate_thresholds()["selected"]["threshold"])


def evaluate_thresholds() -> dict[str, Any]:
    """Measure guardrail behavior on 16 golden and 8 OOS questions."""
    collection, embedder = _load_dense_components()
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text())
    oos = json.loads((ROOT / "data" / "oos_questions.json").read_text())
    golden_scores = [dense_similarity(row["question"], collection, embedder)[0] for row in golden]
    oos_scores = [dense_similarity(row["question"], collection, embedder)[0] for row in oos]
    rows = []
    for threshold in THRESHOLDS:
        golden_answered = sum(score >= threshold for score in golden_scores)
        oos_refused = sum(score < threshold for score in oos_scores)
        combined = golden_answered + oos_refused
        rows.append({
            "threshold": threshold,
            "golden_answered": golden_answered / len(golden),
            "oos_refused": oos_refused / len(oos),
            "combined_correct": combined / (len(golden) + len(oos)),
            "golden_answered_count": golden_answered,
            "oos_refused_count": oos_refused,
        })
    selected = min(rows, key=lambda row: (-row["combined_correct"], row["threshold"]))
    return {"rows": rows, "selected": selected, "golden_scores": golden_scores, "oos_scores": oos_scores}


def update_report(results: dict[str, Any]) -> None:
    report_path = ROOT / "reports" / "partD_support_assistant.md"
    existing = report_path.read_text()
    marker = "## Task 4 — Grounded answers and similarity guardrail"
    prefix = existing.split(marker, 1)[0].rstrip()
    lines = [
        marker,
        "",
        "The answer path uses the Task 3 cross-encoder reranker for context selection. Before generation, the highest dense-cosine similarity is compared with each threshold. Below threshold, generation is skipped and the exact refusal is returned:",
        "",
        f"`{REFUSAL}`",
        "",
        "Threshold evaluation uses 16 golden questions and 8 out-of-scope questions. Golden answered share means the dense score passed the guardrail; OOS refused share means the dense score was below the threshold. Combined correct behavior is the sum of golden answered and OOS refused cases divided by 24.",
        "",
        "| Threshold | Golden answered share | OOS refused share | Combined correct behavior |",
        "|---:|---:|---:|---:|",
    ]
    for row in results["rows"]:
        lines.append(f"| {row['threshold']:.2f} | {row['golden_answered']:.6f} | {row['oos_refused']:.6f} | {row['combined_correct']:.6f} |")
    selected = results["selected"]
    lines += [
        "",
        f"Selected threshold: `{selected['threshold']:.2f}`. Selection maximized combined correct behavior; ties were resolved toward the lower threshold.",
        "",
        "A lower threshold answers more golden questions but risks answering unrelated questions. A higher threshold refuses more out-of-scope questions but can reject legitimate questions phrased differently from the corpus. This guardrail is a retrieval-confidence check, not a substitute for the grounded prompt or later input/output safety controls.",
        "",
        "This section covers Task 4 only; input guards, output guards, and judge evaluation remain pending.",
        "",
    ]
    report_path.write_text(prefix + "\n\n" + "\n".join(lines))


def main() -> None:
    results = evaluate_thresholds()
    update_report(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
