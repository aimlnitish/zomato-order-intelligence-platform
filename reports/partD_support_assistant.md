# Part D — Support Assistant (Task 1: Ticket Triage)

## Evaluation setup

The evaluation uses exactly `tickets.sample(100, random_state=42)` for both prompts.
The six labels and their order are: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.
Few-shot examples were selected from non-evaluation text and validated for text disjointness.

### Zero-shot prompt

- Accuracy: `0.090000`
- Invalid-output rate: `0.810000` (81/100)

| Category | Precision | Recall |
|---|---:|---:|
| account | 0.000000 | 0.000000 |
| delivery_delay | 0.000000 | 0.000000 |
| food_quality | 1.000000 | 0.133333 |
| payment_failure | 0.200000 | 0.043478 |
| refund | 1.000000 | 0.076923 |
| wrong_item | 0.454545 | 0.277778 |

Confusion matrix (rows = actual, columns = predicted; label order is account, delivery_delay, food_quality, payment_failure, refund, wrong_item):

| Actual \ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 0 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 0 | 1 | 0 | 6 |
| food_quality | 0 | 0 | 2 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 1 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 1 | 0 |
| wrong_item | 0 | 0 | 0 | 3 | 0 | 5 |

### Few-shot prompt

- Accuracy: `0.720000`
- Invalid-output rate: `0.150000` (15/100)

| Category | Precision | Recall |
|---|---:|---:|
| account | 1.000000 | 0.461538 |
| delivery_delay | 0.833333 | 0.555556 |
| food_quality | 0.888889 | 0.533333 |
| payment_failure | 0.750000 | 0.913043 |
| refund | 1.000000 | 1.000000 |
| wrong_item | 0.823529 | 0.777778 |

Confusion matrix (rows = actual, columns = predicted; label order is account, delivery_delay, food_quality, payment_failure, refund, wrong_item):

| Actual \ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 6 | 0 | 0 | 0 | 0 | 1 |
| delivery_delay | 0 | 10 | 0 | 6 | 0 | 2 |
| food_quality | 0 | 0 | 8 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 21 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 0 | 2 | 1 | 1 | 0 | 14 |

## Few-shot effect

Few-shot prompting improved accuracy on this fixed sample. This is an observational comparison on the fixed 100-ticket sample; it does not establish a causal improvement.

## Scope

This report covers Part D Task 1 only. Retrieval, RAG, guardrails, and serving remain pending.

## Task 2 — Retrieval index

The 18 help-center documents were indexed as the exact corpus strings `<doc_id>: <text>`.
The source JSON has no separate category field, so the stable document-ID family (for example `RF` or `DL`) was preserved as the `category` metadata value.

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Recursive character chunk size: `300`
- Documents: `18`
- Chunks: `18`; all documents remained single chunks
- Maximum source document text length: `130` characters
- Maximum indexed string length: `142` characters
- Embedding dimension: `384`
- Embedding norm validation: all unit norms within `1e-6`
- Chroma distance: cosine (`hnsw:space=cosine`)
- Persisted collection count: `18`

Metadata-filtered query example: querying the first document embedding with `where={"category": "RF"}` returned `ZPOL-RF-01-0`.

The persisted index is stored under `chroma_store/` and can be rebuilt with `scripts/partD_build_index.py`.

## Task 3 — Retrieval strategies and measurement

The four retrievers were evaluated on all 16 records in `data/golden_set.json`. Dense retrieval reused the persisted Task 2 Chroma collection and normalized `all-MiniLM-L6-v2` query embeddings. BM25 used `re.findall(r"[a-z0-9]+", text.lower())` and returned only positive-score documents. RRF fused the dense and BM25 top 10 with `1/(60+rank)`. The cross-encoder reranked only the hybrid top 10 using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

### Expected-document ranks

| Question | Expected document | Dense rank | BM25 rank | RRF rank | Cross-encoder rank |
|---|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

`miss` means the expected document was absent from that retriever's returned list. Hit Rate@3 counts ranks 1–3 divided by all 16 questions. MRR assigns reciprocal rank to a hit and zero to a miss, then averages over all 16 questions.

### Aggregate results

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| dense | 0.812500 | 0.810417 |
| bm25 | 0.750000 | 0.622396 |
| rrf | 0.875000 | 0.743924 |
| cross_encoder | 0.875000 | 0.861979 |

### Failure analysis

- Query 1 expects `ZPOL-RF-01`. Its measured ranks were dense `2`, BM25 `8`, RRF `3`, and cross-encoder `8`. The likely cause is lexical mismatch or a broad semantic phrase; the measured retrievers that brought it into the top three should be preferred, otherwise the query should use the document's policy term or ID alias.
- Query 4 expects `ZPOL-DL-01`. Its measured ranks were dense `6`, BM25 `1`, RRF `3`, and cross-encoder `1`. The likely cause is lexical mismatch or a broad semantic phrase; the measured retrievers that brought it into the top three should be preferred, otherwise the query should use the document's policy term or ID alias.

This section covers Task 3 only; RAG, thresholding, guardrails, and judging remain pending.

## Task 4 — Grounded answers and similarity guardrail

The answer path uses the Task 3 cross-encoder reranker for context selection. Before generation, the highest dense-cosine similarity is compared with each threshold. Below threshold, generation is skipped and the exact refusal is returned:

`I don't have information about that. Please contact support.`

Threshold evaluation uses 16 golden questions and 8 out-of-scope questions. Golden answered share means the dense score passed the guardrail; OOS refused share means the dense score was below the threshold. Combined correct behavior is the sum of golden answered and OOS refused cases divided by 24.

| Threshold | Golden answered share | OOS refused share | Combined correct behavior |
|---:|---:|---:|---:|
| 0.25 | 1.000000 | 0.750000 | 0.916667 |
| 0.30 | 1.000000 | 0.750000 | 0.916667 |
| 0.35 | 0.812500 | 0.750000 | 0.791667 |
| 0.40 | 0.750000 | 0.750000 | 0.750000 |
| 0.45 | 0.687500 | 1.000000 | 0.791667 |
| 0.50 | 0.375000 | 1.000000 | 0.583333 |

Selected threshold: `0.25`. Selection maximized combined correct behavior; ties were resolved toward the lower threshold.

A lower threshold answers more golden questions but risks answering unrelated questions. A higher threshold refuses more out-of-scope questions but can reject legitimate questions phrased differently from the corpus. This guardrail is a retrieval-confidence check, not a substitute for the grounded prompt or later input/output safety controls.

This section covers Task 4 only; input guards, output guards, and judge evaluation remain pending.
