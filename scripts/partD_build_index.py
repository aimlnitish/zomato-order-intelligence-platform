"""Build the persisted Part D Task 2 help-center retrieval index."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "help_center"
CHROMA_DIR = ROOT / "chroma_store"
CHUNK_SIZE = 300


def recursive_character_split(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Split recursively on paragraph, line, sentence, then character boundaries."""
    if len(text) <= chunk_size:
        return [text]
    separators = ["\n\n", "\n", ". ", " ", ""]
    for separator in separators:
        parts = text.split(separator) if separator else list(text)
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = part if not current else current + separator + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        if len(chunks) > 1 and max(map(len, chunks)) <= chunk_size:
            return chunks
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def load_documents(path: Path = ROOT / "data" / "help_center.json") -> list[dict[str, str]]:
    records = json.loads(path.read_text())
    if not isinstance(records, list) or len(records) != 18:
        raise ValueError("help_center.json must contain exactly 18 documents")
    documents = []
    for record in records:
        if set(record) != {"doc_id", "text"}:
            raise ValueError("each help-center record must contain doc_id and text")
        doc_id, text = str(record["doc_id"]), str(record["text"])
        documents.append({
            "doc_id": doc_id,
            "text": text,
            # The source has no category field; retain its stable ID family as metadata.
            "category": doc_id.split("-")[1],
        })
    return documents


def build_corpus(documents: list[dict[str, str]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in documents:
        corpus_text = f"{document['doc_id']}: {document['text']}"
        for index, chunk in enumerate(recursive_character_split(corpus_text)):
            chunks.append({
                "id": f"{document['doc_id']}-{index}",
                "doc_id": document["doc_id"],
                "text": chunk,
                "category": document["category"],
            })
    return chunks


def build_index(
    model: Any | None = None,
    client_factory: Callable[..., Any] | None = None,
    persist_dir: Path = CHROMA_DIR,
) -> dict[str, Any]:
    """Encode documents, validate embeddings, and persist a cosine Chroma collection."""
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME)
    documents = load_documents()
    chunks = build_corpus(documents)
    assert len(chunks) == 18, "chunk size 300 should leave all 18 documents single-chunk"
    texts = [chunk["text"] for chunk in chunks]
    embeddings = np.asarray(model.encode(texts, normalize_embeddings=True, convert_to_numpy=True))
    assert embeddings.ndim == 2 and embeddings.shape[0] == len(texts)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6, rtol=0), "embeddings must be unit length"

    client_factory = client_factory or chromadb.PersistentClient
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = client_factory(path=str(persist_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"doc_id": chunk["doc_id"], "category": chunk["category"]} for chunk in chunks],
    )

    query_result = collection.query(
        query_embeddings=[embeddings[0].tolist()],
        n_results=1,
        where={"category": documents[0]["category"]},
    )
    return {
        "model_name": MODEL_NAME,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "max_document_text_length": max(len(document["text"]) for document in documents),
        "max_indexed_string_length": max(map(len, texts)),
        "collection_count": collection.count(),
        "metadata_query": query_result,
    }


def update_report(summary: dict[str, Any]) -> None:
    report_path = ROOT / "reports" / "partD_support_assistant.md"
    existing = report_path.read_text() if report_path.exists() else ""
    marker = "## Task 2 — Retrieval index"
    prefix = existing.split(marker, 1)[0].rstrip()
    query_id = summary["metadata_query"]["ids"][0][0]
    query_category = summary["metadata_query"]["metadatas"][0][0]["category"]
    section = f"""{marker}

The 18 help-center documents were indexed as the exact corpus strings `<doc_id>: <text>`.
The source JSON has no separate category field, so the stable document-ID family (for example `RF` or `DL`) was preserved as the `category` metadata value.

- Embedding model: `{summary['model_name']}`
- Recursive character chunk size: `{CHUNK_SIZE}`
- Documents: `{summary['document_count']}`
- Chunks: `{summary['chunk_count']}`; all documents remained single chunks
- Maximum source document text length: `{summary['max_document_text_length']}` characters
- Maximum indexed string length: `{summary['max_indexed_string_length']}` characters
- Embedding dimension: `{summary['embedding_dimension']}`
- Embedding norm validation: all unit norms within `1e-6`
- Chroma distance: cosine (`hnsw:space=cosine`)
- Persisted collection count: `{summary['collection_count']}`

Metadata-filtered query example: querying the first document embedding with `where={{"category": "{query_category}"}}` returned `{query_id}`.

The persisted index is stored under `chroma_store/` and can be rebuilt with `scripts/partD_build_index.py`.
"""
    report_path.write_text(prefix + "\n\n" + section)


def main() -> None:
    summary = build_index()
    update_report(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "metadata_query"}, indent=2))
    print("Metadata-filtered query result:", summary["metadata_query"]["ids"])


if __name__ == "__main__":
    main()
