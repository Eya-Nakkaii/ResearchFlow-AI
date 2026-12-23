# ResearchFlow AI

A multi-agent research assistant that answers questions by retrieving from your own documents, searching the web, or both — then checks its own answer before showing it to you.

[![CI](https://github.com/Eya-Nakkaii/ResearchFlow-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Eya-Nakkaii/ResearchFlow-AI/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**[Live demo](https://researchflow-frontend-tjmg.onrender.com/)** — hosted on Render's free tier: the backend spins down after inactivity, so the first request after a while can take up to ~1 minute to wake up. Give it a moment on the first question.

![Answer with cited sources](docs/screenshots/02-answer.png)

## Why it's different

- **Multi-agent LangGraph pipeline** — router, planner, retriever, cross-encoder reranker, web search, writer, and critic each run as a distinct graph node with shared state, not one long prompt.
- **Double-checked answers** — every answer goes through an LLM critic *and* a deterministic, non-LLM numeric guard that cross-checks cited figures against the retrieved passages in plain Python.
- **Multilingual reranking** — retrieval is reordered by a cross-encoder trained on multilingual data, so French questions get judged on French relevance, not an English-only proxy.
- **Per-session data isolation** — every upload and search is scoped to a session id; two visitors sharing the same deployment never see each other's documents.
- **CI on every push** — GitHub Actions runs the full pytest suite and a frontend lint/build on every push and pull request to `main`.

## Architecture

```mermaid
flowchart LR
    U["Browser"] -->|HTTPS| FE["React frontend\n(Render static site)"]
    FE -->|HTTPS /ask /documents /sources| API["FastAPI backend\n(Render web service)"]
    API --> QD["Qdrant Cloud\n(vector store)"]
    API --> GROQ["Groq API\n(LLM)"]
    API --> TAV["Tavily API\n(web search)"]
```

```mermaid
flowchart TD
    START((start)) --> ROUTER["router"]
    ROUTER --> PLANNER["planner"]
    PLANNER -->|document / hybride| DOC["document\n(Qdrant search + rerank)"]
    PLANNER -->|web| WEB["web\n(Tavily search)"]
    DOC -->|hybride| WEB
    DOC -->|matches found| WRITER["writer"]
    DOC -->|no matches| NOSRC["no_sources"]
    WEB --> WRITER
    WRITER --> CRITIC["critic\n(LLM + numeric guard)"]
    CRITIC -->|revision requested, max 2| WRITER
    CRITIC -->|accepted| END((answer))
    NOSRC --> END
```

## Engineering challenges solved

**1. Data leaking across visitors**
- *Problem:* the vector store and uploaded-files folder were shared globally — any visitor could see, search, or overwrite another visitor's documents.
- *Cause:* no concept of a session anywhere in the retrieval path.
- *Fix:* a per-browser session id (`X-Session-Id` header, validated against path traversal) is threaded through indexing, search, and storage; every chunk is tagged and filtered by it.
- *Proof:* `test_vector_store_isolation.py`, run against a real vector store, verifies two sessions indexing identical content never see each other's results. (commit `f49cc61`)

**2. Blocked event loop under concurrent requests**
- *Problem:* every concurrent request to `/documents` would freeze while one document was being indexed.
- *Cause:* an `async def` route calling a blocking, CPU-bound indexing function inline.
- *Fix:* the blocking call is offloaded to a thread pool (`run_in_threadpool`) so the event loop stays free for other requests.
- *Proof:* commit `046746b`.

**3. Retrieval quality on paraphrased questions**
- *Problem:* a diagnostic test suite using paraphrased (not keyword-matched) questions against a small corpus of similar entities passed only 1 of 4 cases.
- *Cause:* three independent bugs — a naive fixed-size chunker splitting mid-fact, an English-only cross-encoder misjudging French relevance, and a leftover 2-matches-per-page cap (carried over from an earlier ChromaDB version) silently dropping valid chunks.
- *Fix:* a recursive paragraph/sentence-aware chunker, a multilingual cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`), and removal of the page cap.
- *Proof:* all 4 cases pass after the fix, tracked by `test_retrieval_quality.py` in CI. (commit `235099a`) — note this is a small, 4-case regression sample, not a statistically robust benchmark.

**4. Persistent storage without paying for it**
- *Problem:* Render's free web service tier has an ephemeral filesystem — any locally stored vector data is wiped on every restart or redeploy.
- *Cause:* the project originally used an embedded ChromaDB instance written to local disk; Render's paid Disk add-on starts at ~$7.25/month.
- *Fix:* migrated to Qdrant, keeping the same function signatures so the rest of the codebase needed no changes; in production it points at Qdrant Cloud's free tier (4 GB, persistent), while local dev and CI keep using an embedded, on-disk instance with no account needed.
- *Proof:* commit `1a34693`; verified live end-to-end (upload → search → ask) against the Qdrant-backed store.

## Tech stack

| Layer | Technology |
| --- | --- |
| Frontend | React + TypeScript (Vite) |
| API backend | FastAPI + Uvicorn |
| Agent orchestration | LangGraph |
| LLM | Groq API |
| Embeddings | Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Reranking | Cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`) |
| Vector database | Qdrant (embedded locally, Qdrant Cloud free tier in production) |
| Web search | Tavily API |
| Validation | Pydantic |
| CI | GitHub Actions (pytest + frontend lint/build) |

## Quickstart

### Docker (backend + Streamlit UI)

```bash
docker compose up --build
```

This starts the FastAPI backend (`:8000`) and a Streamlit UI (`:8501`) — a functional fallback interface. It does **not** include the React frontend shown above, which isn't containerized for local use.

### Local (all three pieces)

```bash
# 1. Clone and configure
git clone https://github.com/Eya-Nakkaii/ResearchFlow-AI.git
cd ResearchFlow-AI
cp .env.example .env   # fill in GROQ_API_KEY and TAVILY_API_KEY

# 2. Backend
python -m venv .venv
.venv\Scripts\activate        # or: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn api:app --reload --port 8000

# 3. React frontend (separate terminal)
cd frontend
npm install
npm run dev
```

`QDRANT_URL`/`QDRANT_API_KEY` can stay empty for local use — an embedded, on-disk Qdrant instance is created automatically, no account needed.

## Tests

```bash
pytest -q
```

**54 passed** (measured against the current `main`).

## Limitations

- The live demo runs on Render's free tier: cold starts after inactivity, and LLM/web-search calls depend on Groq and Tavily's own rate limits and quotas.
- Per-session isolation prevents visitors from seeing each other's documents, but it is **not authentication** — anyone with the link can use the demo under their own session.
- The 1/4 → 4/4 retrieval-quality result above comes from a small, 4-case regression sample, not a large-scale benchmark.

## Author

**Aya Nakkayi**
[LinkedIn](https://www.linkedin.com/in/eya-nakkayi131313/) · [Portfolio](https://portfolio-eya-kohl.vercel.app/)
