<h1 align="center">AI Career Intelligence Assistant</h1>

<p align="center">
<img alt="Python" src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
<img alt="LangChain" src="https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white">
<img alt="OpenAI" src="https://img.shields.io/badge/OpenAI-chat%20%7C%20embeddings%20%7C%20moderation%20%7C%20Whisper-412991">
<img alt="Qdrant" src="https://img.shields.io/badge/Qdrant-vector%20search-DC244C">
<img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white">
<img alt="Redis" src="https://img.shields.io/badge/Redis-DC382D?logo=redis&logoColor=white">
<img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
</p>

<p align="center"><b>A career assistant that reads your CV and answers from labour-market data, with sources.</b></p>

<p align="center">Built by Sofien Fejji · <a href="https://www.sofienfejji.com">sofienfejji.com</a></p>

---

## What it is

Career advice from a general chatbot sounds confident and is hard to check. I built an assistant that looks for evidence first. It answers from the European ESCO skills and occupations data and the World Economic Forum Future of Jobs reports (2018, 2020, 2023 and 2025), cites what it used, and brings in your CV only when the question needs it.

A classifier decides what each question needs before anything is searched. When there is not enough evidence, the assistant still answers, but the answer is labelled as a general answer and carries no citations. I built it in April 2026.

## What to look at

| | Where |
| --- | --- |
| 🧭 **Intent-first routing**: five intents decided by one model call before any retrieval | `src/career_intel/tools/registry.py` (`route_query`), `src/career_intel/orchestration/chain.py` |
| 📚 **Retrieval and evidence grading**: query rewriting, several search queries, rule-based reranking, evidence graded strong, weak or none | `src/career_intel/rag/retriever.py`, `src/career_intel/rag/rerank.py` |
| 🛡️ **Security**: input guards, encoded-attack checks, moderation, untrusted-data wrapping, output redaction, rate limits | `src/career_intel/security/`, [docs/security.md](docs/security.md) |
| 🧪 **Tests and evaluation**: 308 test functions, a golden question set and RAGAS scripts | `tests/`, `src/career_intel/evaluation/`, `scripts/run_ragas.py` |

## Key capabilities

| Feature | Description |
|---------|-------------|
| **Intent-first routing** | One LLM call classifies the question (small_talk, general_knowledge, domain_specific, tool_required, dynamic_runtime) before deciding actions, with calibrated domain-trend bias for data/AI labor-market queries. `dynamic_runtime` (date and time) is answered by plain code |
| **Advanced RAG** | Query rewriting, multi-query retrieval, profile-aware deterministic reranking, metadata filtering, evidence grading (strong, weak or none), citation-grounded answers. With no usable evidence, the reply is a general answer labelled as such, with no citations |
| **Labelled answers** | Every reply is marked as `rag` (sourced, must cite), `tool` or `llm_fallback` (general, not grounded). The UI shows the label and a sources panel |
| **CV-aware assistance** | Secure CV upload, token-safe processing, risk scoring, CV context included only when relevant |
| **Tool calling** | Skill gap analyzer, role comparison, learning plan generator |
| **End-to-end streaming** | SSE streaming with fast-path for conversational intents, status events for retrieval |
| **Speech-to-text** | In-app mic (`streamlit-audiorec` / MediaRecorder → WAV) or sidebar file upload → `POST /speech/transcribe` → editable transcript → normal chat pipeline |
| **Multi-layer security** | Heuristic guards, encoded-attack detection, OpenAI moderation, structural sanitization, randomized boundaries, output redaction, model-override allowlisting, scoped rate limiting |
| **Evaluation framework** | Golden dataset, routing accuracy checks, citation integrity, retrieval hit metrics, offline RAGAS scoring |

## Architecture

```mermaid
flowchart TB
    subgraph client ["Client Layer"]
        UI["Streamlit UI<br/>(chat + mic + CV + sources)"]
        Mic["Browser MediaRecorder<br/>(st_audiorec → WAV)"]
    end

    subgraph api ["API Layer (FastAPI)"]
        Chat["POST /chat"]
        Stream["POST /chat/stream (SSE)"]
        CV["POST /cv/process"]
        Speech["POST /speech/transcribe"]
        Health["GET /health/*"]
        Guards["Input Guards + Rate Limiting"]
    end

    subgraph orchestration ["Orchestration"]
        Router["Intent Router (LLM)"]
        Chain["Chain / Stream Engine"]
        Synth["Synthesizer"]
        CTX["Context Builder"]
        Tools["Tool Registry"]
        Runtime["Runtime Utility<br/>(date and time)"]
    end

    subgraph rag ["RAG Layer"]
        Rewrite["Query Rewriter"]
        Retriever["Multi-query Retriever"]
        Reranker["Deterministic Reranker<br/>(on by default, configurable)"]
        Grade["Evidence Grade<br/>(strong / weak / none)"]
        Chunks["Chunk Builder + Citation Map"]
    end

    subgraph data ["Data Layer"]
        Qdrant[("Qdrant")]
        Postgres[("Postgres")]
        Redis[("Redis")]
    end

    subgraph providers ["External Providers"]
        OpenAI["OpenAI API<br/>(Chat + Embeddings + Moderation + Whisper)"]
    end

    Mic --> UI
    UI -->|"HTTP/JSON + SSE"| api
    Chat --> Guards --> Chain
    Stream --> Guards --> Chain
    CV --> Guards
    Speech -->|"multipart audio"| OpenAI

    Chain --> Router
    Router -->|"small_talk / general_knowledge"| Synth
    Router -->|"dynamic_runtime"| Runtime
    Router -->|"domain_specific"| Rewrite
    Rewrite --> Retriever --> Reranker --> Grade --> Chunks --> CTX --> Synth
    Router -->|"tool_required"| Tools --> Synth

    Retriever --> Qdrant
    Chain --> OpenAI
    Guards --> Redis
```

Key design choices:

- **Intent first.** Conversational intents skip retrieval and answer fast. Only domain questions pay for search.
- **Evidence is graded, not assumed.** An answer only counts as sourced when the retrieved passages clear both a similarity threshold and a reranking threshold. A sourced answer must cite; if the model returns missing or invalid citations, it is generated again.
- **Reranking knows the source.** Fixed rules, not a model, with a profile per source type: ESCO relations, ESCO taxonomy, general ESCO records and WEF report passages.
- **The CV is opt-in per question.** The router decides, question by question, whether the CV is sent.
- **One deployment.** By default the Streamlit app runs the whole pipeline in-process, so it can be deployed as a single app. The FastAPI service is there for an API-first setup.

## Quickstart

### Prerequisites

- Python 3.11 or 3.12 (recommended: 3.11.9 for Cloud parity)
- [uv](https://docs.astral.sh/uv/) package manager
- Docker & Docker Compose (for Qdrant, Postgres, Redis)

### 1. Clone and set up environment

```bash
git clone https://github.com/Fejjii/Career-Consultant-Platform.git && cd Career-Consultant-Platform
cp .env.example .env    # fill in OPENAI_API_KEY and other secrets
```

### 2. Start infrastructure

```bash
docker compose up -d    # starts Qdrant, Postgres, Redis
```

### 3. Install dependencies

```bash
uv sync
```

### 4. Load the data

The source data is not in this repository. Download the ESCO CSV files (English) and the four WEF Future of Jobs reports as PDFs, place them under `data/raw/esco/` and `data/raw/wef/` (exact file names in [docs/architecture.md](docs/architecture.md#data-sources-and-transformation)), then index them into Qdrant:

```bash
uv run python scripts/ingest_raw.py
```

### 5. (Optional) Run the API

```bash
uv run uvicorn career_intel.api.main:app --reload
```

### 6. Run the Streamlit UI (default direct mode)

```bash
uv run streamlit run streamlit_app/app.py
```

By default, the UI runs orchestration directly in-process (`STREAMLIT_DIRECT_MODE=true`).
Use external API mode only when explicitly needed:

```bash
export STREAMLIT_DIRECT_MODE=false
export CAREER_INTEL_API_BASE_URL=http://localhost:8000
uv run streamlit run streamlit_app/app.py
```

### 7. Run tests and lint

```bash
uv run python -m pytest tests/ --ignore=tests/integration -v
uv run ruff check src/ tests/
```

## Tests

- **308 test functions in 48 files** under `tests/`: routing, retrieval and citations, security and injection cases, the API, the Streamlit client and the tools. This is a static count of `def test_` functions (8 Dec 2026), not a pass rate.
- `tests/conftest.py` injects a fake OpenAI key and a development environment for every test.
- A CI workflow is defined in `.github/workflows/ci.yml` (Ruff lint and format, pytest on Python 3.11 and 3.12). It has no recorded runs yet, so I make no claim about a CI result here.

## Project structure

```
src/career_intel/
  config/          # Pydantic BaseSettings, env loading
  api/             # FastAPI routers (chat, cv, speech, health, ingest, feedback, evaluation, metrics)
  orchestration/   # Chain, stream engine, context builder, prompts, synthesizer
  rag/             # Ingestion, chunking, embeddings, retrieval, citation mapping
  tools/           # Intent-first router, skill gap, role compare, learning plan
  security/        # Multi-layer guards, sanitization, risk scoring, rate limiting
  services/        # CV processor; speech transcription (isolated from orchestration)
  storage/         # Postgres, Redis, Qdrant client wrappers
  llm/             # Centralized LLM/embedding client factory with retry/backoff
  logging/         # Structured logging setup
  schemas/         # Shared Pydantic models (API + domain + routing)
  evaluation/      # Golden datasets, eval runner, routing accuracy, metrics
streamlit_app/     # Streamlit UI; audiorec bridge (keyed mic) + speech_client (HTTP to /speech/transcribe)
tests/             # Unit, orchestration, RAG, security, API, tool tests
docs/              # Architecture, security, evaluation, RAG pipeline docs
```

## Request lifecycle

```mermaid
sequenceDiagram
    participant U as User (Streamlit)
    participant A as FastAPI
    participant G as Input Guards
    participant R as Router (LLM)
    participant RAG as RAG Pipeline
    participant T as Tools
    participant S as Synthesizer
    participant L as LLM (OpenAI)

    U->>A: POST /chat/stream
    A->>G: validate_input_deep
    G-->>A: ok
    A->>R: route_query(query)
    R->>L: classify intent
    L-->>R: {intent, tool, use_cv}
    R-->>A: RouterDecision

    alt intent = small_talk / general_knowledge
        A->>L: stream direct response
        L-->>U: SSE tokens (fast path)
    else intent = domain_specific / tool_required
        A->>RAG: rewrite + retrieve + rerank (optional)
        RAG-->>A: chunks
        opt intent = tool_required
            A->>T: execute_tool
            T-->>A: ToolCallResult
        end
        A->>S: synthesize_answer(chunks, tools, cv)
        S->>L: stream grounded response
        L-->>U: SSE tokens + citations
    end
```

## CV upload flow

```mermaid
sequenceDiagram
    participant U as User
    participant ST as Streamlit
    participant API as POST /cv/process
    participant P as CV Processor
    participant RS as Risk Scorer

    U->>ST: upload PDF/DOCX/TXT
    ST->>API: multipart file upload
    API->>P: validate + extract + clean + truncate
    P-->>API: cv_text
    API->>RS: score_cv_risk(cv_text)
    RS-->>API: CVRiskScore
    API-->>ST: {cv_text, risk_score, warnings}
    ST->>ST: store cv_text in session

    Note over ST,API: On subsequent chat, cv_text is included<br/>in request body only when router says use_cv=true
```

## Speech-to-text flow

**Primary:** the main chat area embeds the [`streamlit-audiorec`](https://pypi.org/project/streamlit-audiorec/) component (browser **MediaRecorder** → WAV in the iframe). When you finish a clip, Python receives WAV bytes and calls `POST /speech/transcribe` with header `X-Speech-Source: mic`. A **keyed wrapper** (`streamlit_app/audiorec_bridge.py`) remounts the component after each clip so the same recording is not transcribed twice on every rerun.

**Fallback:** sidebar multipart upload with `X-Speech-Source: upload`.

In both cases, a successful transcript is inserted into the speech draft and then auto-queued through the normal chat path. If a draft remains visible after an interrupted send, you can still edit/resend or discard it. `POST /chat` and `POST /chat/stream` are unchanged.

```mermaid
sequenceDiagram
    participant U as User
    participant BR as Browser (MediaRecorder)
    participant ST as Streamlit
    participant SP as POST /speech/transcribe
    participant OA as OpenAI (Whisper)
    participant CH as POST /chat or /stream

    U->>BR: click record / stop (user gesture)
    BR-->>ST: WAV bytes via st_audiorec iframe
    ST->>SP: multipart file + X-Speech-Source: mic
    SP->>SP: validate size, type, magic bytes
    SP->>OA: transcribe
    OA-->>SP: text (+ optional language/duration)
    SP-->>ST: JSON transcript
    ST->>ST: draft visible in UI
    ST->>CH: auto-queue transcript through normal chat path
    ST->>CH: same payload as typed chat (messages + session_id + cv_text)
    CH-->>ST: normal assistant reply (RAG/tools/streaming as usual)
```

### Configuration

| Variable | Purpose |
|----------|---------|
| `MAX_SPEECH_FILE_BYTES` | Max upload size (default 25 MB) |
| `SPEECH_ALLOWED_EXTENSIONS` | Comma-separated list (default `wav,mp3,m4a,webm`) |
| `OPENAI_TRANSCRIPTION_MODEL` | e.g. `whisper-1` |
| `SPEECH_TRANSCRIPTION_TIMEOUT_SECONDS` | Client timeout for the transcription HTTP call |
| `X-Speech-Source` (request header) | Optional: `mic` or `upload` for structured logs (`speech_upload_received`, `transcription_*`) |

### Manual test checklist (speech)

1. Start the API and `uv run streamlit run streamlit_app/app.py` (localhost is a secure context for `getUserMedia`).
2. Record a short phrase with the in-app recorder; confirm a transcript appears and is auto-queued through the usual chat path.
3. If a draft remains visible after an interrupted send, edit/resend or discard it and confirm the assistant responds through the usual chat/streaming path.
4. Click **Discard transcript** and confirm the draft clears and you can record again.
5. Block microphone in the browser; confirm the caption suggests sidebar upload; upload a small `.wav` and use **Transcribe file**.
6. Use **New** in the sidebar and confirm speech draft and mic remount state reset.

### API: `POST /speech/transcribe`

- **Request:** multipart field `file` (audio).
- **Success:** `{ "text", "provider", "language", "duration_seconds", "warnings" }`.
- **Errors:** `400` invalid/empty/corrupt, `413` too large, `422` empty transcript after normalization, `502` provider failure.
- **Development:** response may include header `X-Transcription-Latency-Ms`.

## Streamlit Community Cloud deployment

This repo supports **single-deployment Streamlit mode**: the UI executes backend orchestration in-process by default (`STREAMLIT_DIRECT_MODE=true`), so Streamlit Cloud does not require a separately reachable FastAPI service.

1. Ensure these files exist:
   - `streamlit_app/requirements.txt` (Streamlit + in-process backend runtime deps)
   - `runtime.txt` at repo root (`python-3.11.9`)
2. Keep the app directory free of conflicting dependency specs (no `pyproject.toml` / `uv.lock` inside `streamlit_app/`).
3. In Streamlit Community Cloud, set **Main file path** to `streamlit_app/app.py`.
4. Set secrets/environment variables in Streamlit Cloud:
   - `STREAMLIT_DIRECT_MODE=true` (recommended default)
   - `OPENAI_API_KEY`
   - data-store URLs needed by retrieval (for example `QDRANT_URL`)
5. Redeploy (or reboot) after changing dependencies or runtime.

### Required Streamlit secrets

- Basic chat (LLM): `OPENAI_API_KEY`
- Retrieval (RAG): `QDRANT_URL` (plus collection/name overrides if used)
- Speech transcription: `OPENAI_API_KEY`
- Optional external backend mode only: `CAREER_INTEL_API_BASE_URL` (when `STREAMLIT_DIRECT_MODE=false`)

### OpenAI key resolution order

At runtime, the app resolves OpenAI credentials in this order:
1. Validated user key from the sidebar (BYOK)
2. Streamlit secret `OPENAI_API_KEY`
3. Environment variable `OPENAI_API_KEY`

If none are available, the app stays up and shows an actionable message in the UI.

### Retrieval config notes

- `QDRANT_URL` is required to enable retrieval.
- `QDRANT_API_KEY` is required for managed/cloud Qdrant endpoints and optional for local instances.

### Optional external backend mode

If you intentionally run Streamlit against a separate FastAPI backend:
- set `STREAMLIT_DIRECT_MODE=false`
- set `CAREER_INTEL_API_BASE_URL` to the reachable backend URL
- keep `streamlit_app/app.py` as the Streamlit entrypoint

## Documentation

- [Architecture](docs/architecture.md)
- [Security](docs/security.md)
- [RAG Pipeline](docs/rag_pipeline.md)
- [Evaluation](docs/evaluation.md)
- [Workflows](docs/workflows.md)

Production note: uploaded CV/audio inputs are validated before parsing or transcription, unsupported BYOK model overrides are rejected server-side, and citations do not expose local file paths.

## Data sources

- **ESCO**: occupations, skills, occupation-skill relations, ISCO groups, and skills hierarchy are used to generate structured ESCO documents for retrieval.
- **WEF**: Future of Jobs reports (2018, 2020, 2023, 2025) are ingested for labor-market trends and demand signals.

## Evaluation

- **Golden dataset concept**: curated prompts cover domain-specific, fallback, and source-sensitive behaviors to detect regressions in routing and grounding.
- **RAGAS setup**: offline evaluation scripts score grounding and answer quality (faithfulness, relevancy, context precision/recall) and write timestamped reports under `reports/ragas/`.

## Known limitations

- The router relies on a single LLM call; ambiguous phrasing can still misclassify despite domain-trend calibration
- Multilingual injection detection depends on OpenAI's moderation API coverage
- CV parsing supports PDF/DOCX/TXT only; scanned/image-only PDFs will fail
- Mic capture requires a **secure context** (HTTPS or localhost); denied permissions show a short caption; use sidebar upload as fallback
- No live/streaming transcription (record → stop → batch transcribe only)
- No user authentication; sessions are browser-local
- ESCO coverage is still partial in some occupation-skill relation pathways
- YouTube integration is not yet available in the runtime retrieval path
- Retrieval sufficiency remains a gap for edge-case queries with sparse corpus evidence

## Next steps

- Make routing more reliable than a single classification pass.
- Add retrieval-quality gating to better detect insufficient evidence before synthesis.
- Extend corpus coverage (deeper ESCO backfill plus additional trusted external sources).

## RAG runtime flags

| Variable | Purpose |
|----------|---------|
| `RAG_ENABLE_RERANKING` | Enables post-retrieval deterministic reranking (`true` by default). When `false`, vector-search order is preserved and only top-k truncation is applied. |

### Profile-aware reranking behavior

- `esco_relation`: strong relation-centric reranking; prioritizes `relation_detail` / `relation_summary`.
- `esco_taxonomy`: taxonomy-pure reranking; strongly prioritizes `taxonomy_mapping` / `isco_group_summary` and penalizes low-signal relation bleed.
- `esco_general`: balanced lexical + metadata reranking across ESCO summaries and relations.
- `wef_general`: light reranking suitable for WEF report passages; no ESCO-specific boosts.

Profile selection occurs after retrieval candidate creation and before final `rag_top_k` chunk selection.

## License

MIT
