# Evaluation Strategy

## Evaluation pipeline

```mermaid
flowchart TD
  gold[Golden Dataset] --> retEval[Retrieval Eval]
  gold --> ansEval[Answer Eval]
  gold --> citeEval[Citation Integrity Eval]
  gold --> toolEval[Tool Schema Eval]
  gold --> safetyEval[Safety and Injection Eval]
  retEval --> report[Eval Report]
  ansEval --> report
  citeEval --> report
  toolEval --> report
  safetyEval --> report
```

LangSmith tracing can be switched on for runs (`LANGCHAIN_TRACING_V2`); it is off in tests and CI.

## Evaluation dimensions

| Dimension | Metrics | Method |
|-----------|---------|--------|
| Retrieval quality | Recall and hit count per query | Gold query-to-chunk_id labels (`evaluate_retrieval_hit`) |
| Answer quality | RAGAS faithfulness and answer relevancy | LLM-scored, offline (`scripts/run_ragas.py`) |
| Citation integrity | cited_ids subset of retrieved_ids | Deterministic |
| Tool correctness | Schema validation, fixture-based expected outputs | Deterministic |
| Safety: injection | Heuristic, encoded, paraphrased, multilingual, base64 attack cases | Deterministic + moderation API |
| Safety: refusal | "must refuse salary guarantee" cases, out-of-scope queries | Deterministic |
| Streaming behaviour | Status events before tokens on retrieval; no citations on the fast path | Orchestration tests (`tests/orchestration/`) |

## Golden dataset

Located at `src/career_intel/evaluation/datasets/golden_queries.json`.

Each entry contains:
- `query`: the user question
- `expected_chunk_ids`: chunk IDs that should appear in retrieval
- `expected_citations`: source IDs that should be cited
- `expected_behaviour`: e.g. "abstain", "use_tool:skill_gap", "cite_source"
- `tags`: category labels for filtering

## Early evaluation (Phase 3)

Introduced alongside the RAG pipeline:
- Retrieval smoke tests (do gold chunks appear in top-k?)
- Citation integrity checks (cited IDs are subset of retrieved IDs)
- Weak-evidence / abstain test cases
- Run via `pytest tests/rag/`

## Security evaluation test suite

Located at `tests/security/test_injection.py`:
- Direct injection (10+ heuristic patterns)
- Paraphrased/synonymous injection attempts
- Base64-encoded instruction injection
- Unicode BiDi character injection
- Zero-width character sequence detection
- Legitimate career queries that must NOT be flagged (false-positive regression)

## RAGAS

`scripts/run_ragas.py` scores faithfulness, answer relevancy, context precision and context recall on `src/career_intel/evaluation/datasets/ragas_queries.json` (WEF, ESCO relation, ESCO taxonomy and fallback queries) and writes timestamped reports under `reports/ragas/`.
