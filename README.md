
# ResearchFlow AI

**A multi-agent research assistant combining document retrieval, web search, structured planning, answer generation, and automated evaluation.**

ResearchFlow AI is a hands-on AI engineering project built with **FastAPI, LangGraph, Groq, ChromaDB, a cross-encoder reranker, Sentence Transformers, Tavily, Pydantic, and Streamlit**. It lets users upload PDF/TXT documents, ask research questions, and generate source-grounded answers with an evaluation and revision workflow.

> **Project status:** Working local prototype with a decoupled API/UI architecture. Containerized for deployment (Docker); a public demo is not yet available.

## Key features

- **Document ingestion:** Extract text from PDF/TXT files, split it into chunks, generate embeddings, and index them in ChromaDB.
- **Incremental indexing:** Add a document without rebuilding the entire vector database.
- **Session-scoped documents:** Each browser session gets its own view of the vector store (via an `X-Session-Id` header); uploads and retrieval never leak across visitors sharing the same deployment.
- **Document selection:** Search across all indexed files or restrict retrieval to a selected document.
- **Hybrid retrieval:** Combine local semantic search with Tavily web search.
- **Cross-encoder reranking:** Vector search shortlists candidates by embedding distance; a cross-encoder (`ms-marco-MiniLM-L-6-v2`) rescores the (question, passage) pairs jointly before the best passages reach the Writer.
- **Research Planner:** Decompose complex questions into sub-questions before retrieval; skip planning for simpler queries.
- **LangGraph orchestration:** Coordinate routing, retrieval, writing, evaluation, and revisions through a shared state.
- **Writer:** Produce French answers grounded in retrieved passages, with source references such as `[S1]`.
- **Critic and Numeric Guard:** Evaluate responses with an LLM and targeted deterministic numeric checks; request revisions when needed.
- **FastAPI backend:** `/documents`, `/sources`, and `/ask` endpoints expose the pipeline independently of any UI.
- **Streamlit interface:** Calls the API over HTTP. Upload files, choose the retrieval mode, inspect sources and evaluation results, and export a Markdown report.
- **Optional tracing:** LangGraph nodes are instrumented with Langfuse; it activates automatically when `LANGFUSE_PUBLIC_KEY` is set, and stays a no-op otherwise.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI"] -->|HTTP| API["FastAPI backend"]
    API --> R["Router"]
    R --> P{"Complex question?"}
    P -->|Yes| PL["Research Planner / Groq"]
    P -->|No| Q["Direct retrieval"]
    PL --> RET["Retrieval : ChromaDB ANN search"]
    Q --> RET
    RET --> RR["Cross-encoder reranker"]
    RR --> W["Tavily / Web search"]
    RR --> WR["Writer / Groq"]
    W --> WR
    WR --> C["Critic LLM + Numeric Guard"]
    C --> S{"Supervisor"}
    S -->|Revision requested| WR
    S -->|Accepted or revision limit| O["Answer, sources and evaluation"]
```

The UI and the orchestration engine are two separate processes communicating over HTTP (`api.py` exposes the LangGraph pipeline; `app.py` is a thin HTTP client). The routing stage supports four modes: `auto`, `document`, `web`, and `hybride`. The exact execution path depends on the selected mode, question, and available sources. The revision loop is capped at two revisions.

## Tech stack

| Layer | Technology |
| --- | --- |
| API backend | FastAPI + Uvicorn |
| Agent orchestration | LangGraph |
| LLM and research planning | Groq API |
| Reranking | Cross-encoder (`sentence-transformers`, `ms-marco-MiniLM-L-6-v2`) |
| Structured output and validation | Pydantic |
| Embeddings | Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Vector database | ChromaDB (local persistent collection) |
| Web search | Tavily API |
| PDF processing | pypdf |
| Observability | Langfuse (optional, env-gated) |
| User interface | Streamlit (dark theme, HTTP client of the API) |
| Containerization | Docker + docker-compose |
| CI | GitHub Actions (pytest) |
| Language | Python 3.12 (local development) |

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Eya-Nakkaii/ResearchFlow-AI.git
cd ResearchFlow-AI
```

### 2. Create a Python environment

Python 3.12 is used for local development.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

### 3. Configure API keys

Copy `.env.example` to `.env` and set the required keys:

```bash
cp .env.example .env
```

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
TAVILY_API_KEY=your_tavily_api_key
```

Never commit `.env` or real API keys.

### 4. Start the application

The API and the UI are two separate processes.

```bash
# Terminal 1 : backend
python -m uvicorn api:app --reload --port 8000

# Terminal 2 : frontend
python -m streamlit run app.py
```

Open the local address displayed by Streamlit (usually `http://localhost:8501`). The API docs are available at `http://localhost:8000/docs`. Upload a PDF/TXT from the sidebar and index it before selecting it for document-based questions.

### 5. Or run everything with Docker

```bash
docker compose up --build
```

This starts the API on `:8000` and the UI on `:8501`, with `chroma_db/` and `documents/` persisted in named volumes.

## Deployment (Render)

`render.yaml` defines both services as a Render Blueprint, built from the same Dockerfiles used locally.

1. Push this repo to GitHub (already done if you're reading this there).
2. On [Render](https://render.com), **New > Blueprint**, pick this repo. Render reads `render.yaml` and proposes `researchflow-api` and `researchflow-ui`.
3. Before the first deploy, set the secret env vars Render will prompt for on `researchflow-api`: `GROQ_API_KEY`, `TAVILY_API_KEY` (and `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` only if you use Langfuse — leave blank otherwise).
4. Deploy. Once `researchflow-api` is live, copy its public URL (`https://researchflow-api-xxxx.onrender.com`) and set it as `API_BASE_URL` on `researchflow-ui` (Render dashboard > that service > Environment), then redeploy the UI.

**Free-tier limitation:** Render's free web services have an ephemeral filesystem — `chroma_db/` and `documents/` are wiped on every restart/redeploy, and the service spins down after 15 minutes of inactivity (losing state on the next wake-up). Indexed documents will not survive that. For a persistent demo, attach a paid Render Disk to `researchflow-api` and mount it at `/app/chroma_db` and `/app/documents`, or point `vector_store.DB_PATH`/`rag_prepare.DOCUMENTS_DIR` at a managed external store.

## Example workflow

1. Upload and index a PDF report.
2. Select the document under **Document à interroger**.
3. Choose `document` for document-only questions or `hybride` to compare it with external material.
4. Ask a question, for example: *Compare the anomaly detection methods in my report with recent approaches.*
5. Review the generated answer, retrieved source passages, Critic feedback, and Markdown export.

## Main project modules

| File | Responsibility |
| --- | --- |
| `api.py` | FastAPI backend: document upload/indexing, sources, `/ask` |
| `app.py` | Streamlit UI, calls the API over HTTP |
| `graph_hybrid.py` | LangGraph state and orchestration |
| `reranker.py` | Cross-encoder reranking of retrieved passages |
| `tracing.py` | Optional Langfuse instrumentation (no-op without keys) |
| `planner.py` | Groq-based research planning |
| `schemas.py` | Pydantic research plan schema |
| `rag_prepare.py` | Document loading and chunking |
| `embeddings.py` | Sentence Transformer embeddings |
| `vector_store.py` | ChromaDB indexing and semantic retrieval |
| `web_search.py` | Tavily web search |
| `evaluator.py` | LLM-based response evaluation |
| `quality_checks.py` | Deterministic numeric consistency checks |
| `archive/` | Earlier learning-stage iterations of the graph (kept for reference, not imported by the app) |

## Limitations and next steps

This is a **portfolio/research prototype**, not a production-grade fact-verification system.

- LLM evaluation scores do **not** guarantee factual correctness.
- The Numeric Guard only checks supported numeric patterns; `0` checked claims means it did not verify numeric statements in that response.
- Web search and model calls depend on third-party APIs, their quotas, and network access.
- ChromaDB and uploaded documents are stored locally, scoped per browser session (`X-Session-Id` header, generated client-side) so different visitors never see each other's uploads. Persistence across deployments/restarts still needs an explicit volume strategy for cloud hosting.
- Public deployment will require abuse prevention, limits on uploads/API usage, and review of secret management and dependency compatibility.
- The dark theme is CSS injected on top of Streamlit's internal DOM (`data-testid` attributes), which is not a stable public API — a Streamlit upgrade can silently break the styling. This is a styled prototype, not a standalone frontend.
- The FastAPI backend has no authentication or rate limiting; it is safe for local/single-user use but must not be exposed publicly as-is.

**Planned:** a deployment-ready public demo (Streamlit Cloud or Render/Railway via the provided Docker images), hardened citation validation, and further evaluation of research quality (e.g. RAGAS metrics).

## Security

Do not upload confidential documents to a public demo. API keys belong in environment variables or the hosting platform's secret manager. Local `.env`, ChromaDB data, and uploaded documents are excluded from new Git commits by `.gitignore`; files committed previously may still exist in Git history.

## Author

Developed as a hands-on project to explore **AI engineering, retrieval-augmented generation (RAG), agent orchestration, and LLM evaluation**.
