# RAG Pipeline

## Pipeline overview

```mermaid
flowchart TD
  userQuery[User Query] --> inputGuard[Input Guards]
  inputGuard --> queryRewrite[Query Rewrite]
  queryRewrite --> metaInfer[Metadata Inference]
  metaInfer --> vectorSearch[Vector Search: Qdrant]
  vectorSearch --> fuseDedup[Fuse and Deduplicate]
  fuseDedup --> optionalRerank[Deterministic Rerank]
  optionalRerank --> grade[Evidence Grade]
  grade --> contextPack[Context Pack with Citation IDs]
  contextPack --> llmSynthesis[LLM Synthesis]
  llmSynthesis --> outputGuard[Output Guards]
  outputGuard --> response[Assistant Response]
```

## What makes this "advanced" RAG

| Technique | Description |
|-----------|-------------|
| Query rewriting | Clarify intent, expand acronyms, remove noise |
| Metadata filtering | Filter by year, source type, occupation code |
| Deduplication | Drop near-identical chunks by normalized text fingerprint |
| Deterministic reranking | Rule-based, profile-aware rerank (vector score, lexical and title overlap, metadata boosts). On by default, switchable with `RAG_ENABLE_RERANKING` |
| Citation contract | Every factual claim must cite `[n]` |
| Evidence grading | Evidence is graded strong, weak or none. With none, the reply is a general answer labelled `llm_fallback`, with no citations |
| Evaluation hooks | Retrieval and answer metrics wired from Phase 3 |

## Ingestion pipeline

```
raw files → normalize → extract text/tables → chunk → enrich metadata → embed → upsert Qdrant → record lineage in Postgres
```

### Chunking strategy

- **WEF reports and generated ESCO documents** (`scripts/ingest_raw.py`): sentence-aware token chunks, 400 tokens with 80 tokens of overlap by default (`rag_chunk_size_tokens`, `rag_chunk_overlap_tokens`). Reports are split into sections first.
- **Pilot files** (`scripts/ingest_pilot.py`): heading-aware Markdown chunks; CSV files become one chunk per row.
- **ESCO:** generated document types (`occupation_summary`, `skill_summary`, `relation_detail`, `taxonomy_mapping`, `isco_group_summary`) with occupation, skill and ISCO IDs in the metadata.

### Metadata (per chunk payload in Qdrant)

`source_id`, `source_type`, `title`, `section`, `page_or_loc`, `publish_year`, `license`, `occupation_code`, `skill_id`, `uri`, `chunk_index`, `parent_doc_id`

## Retrieval flow

1. Input guard validation
2. Query rewrite (LLM-assisted)
3. Infer metadata filters from query
4. Embedding search in Qdrant with several query variants (the rewritten query, the normalized original, and an ESCO relation variant when relevant), 15 candidates by default
5. Merge by point ID (max score), drop hits below the similarity threshold, deduplicate; if filters return nothing, retry without filters
6. Deterministic, profile-aware rerank, then keep the top 8 by default
7. Grade the evidence: strong, weak or none
8. Build context window with pre-labeled citation IDs
9. LLM synthesis with citation contract prompt
10. Validate that every citation maps to a retrieved chunk; a draft with missing or invalid citations is regenerated once

## Citation format

Inline `[n]` references mapped to source cards containing: title, section, year, excerpt, URI.
