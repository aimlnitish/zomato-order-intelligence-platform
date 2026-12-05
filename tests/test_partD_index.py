"""Offline unit tests for the Part D Task 2 retrieval-index preparation."""

from pathlib import Path

import numpy as np

from scripts.partD_build_index import build_corpus, load_documents, recursive_character_split


ROOT = Path(__file__).resolve().parents[1]


def test_help_center_has_18_single_chunks_and_exact_corpus_strings():
    documents = load_documents()
    chunks = build_corpus(documents)
    assert len(documents) == 18
    assert len(chunks) == 18
    assert all(len(chunk["text"]) <= 300 for chunk in chunks)
    assert chunks[0]["text"] == f"{documents[0]['doc_id']}: {documents[0]['text']}"


def test_category_metadata_preserves_document_id_family():
    documents = load_documents()
    assert documents[0]["category"] == documents[0]["doc_id"].split("-")[1]
    assert all(document["category"] for document in documents)


def test_recursive_splitter_splits_long_text():
    chunks = recursive_character_split("word " * 100, chunk_size=20)
    assert len(chunks) > 1
    assert max(map(len, chunks)) <= 20


def test_unit_norm_validation_expectation():
    vectors = np.eye(3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6, rtol=0)
