
import os
import re
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from graph_hybrid import graph
from rag_prepare import DOCUMENTS_DIR
from vector_store import get_indexed_sources, index_file

MAX_UPLOAD_MB = 20
ALLOWED_EXTENSIONS = {".pdf", ".txt"}
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# This is a public demo with no auth or payment wall, and /ask spends real
# Groq and Tavily quota on every call, so it needs its own abuse guards
# rather than relying on the providers' own limits. Kept in memory and
# reset on restart, like the rest of this project's guardrails - enough
# for a single Render instance, not meant to survive a restart or scale
# across several.
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
MAX_DAILY_ASK_CALLS = int(os.getenv("MAX_DAILY_ASK_CALLS", "200"))

_request_times: dict[str, list[float]] = defaultdict(list)
_daily_ask_count: dict[str, int] = {}


def _client_key(request: Request) -> str:
    # Render sits behind a proxy (Cloudflare), so the real client address
    # is in X-Forwarded-For, not request.client.host.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(request: Request) -> None:
    """Sliding-window limit per client on expensive endpoints, so one
    client can't burst through the Groq/Tavily quota or fill the disk
    with uploads."""
    key = _client_key(request)
    now = time.monotonic()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS
    recent = [t for t in _request_times[key] if t > window_start]
    if len(recent) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(status_code=429, detail="Trop de requetes. Reessaie dans une minute.")
    recent.append(now)
    _request_times[key] = recent


def enforce_daily_ask_cap() -> None:
    """Hard cap on LLM-backed /ask calls across all clients combined, so a
    slow trickle from many different clients can't exhaust the daily quota
    either."""
    today = date.today().isoformat()
    count = _daily_ask_count.get(today, 0)
    if count >= MAX_DAILY_ASK_CALLS:
        raise HTTPException(
            status_code=429,
            detail="Limite quotidienne de requetes IA atteinte. Reessaie demain.",
        )
    _daily_ask_count[today] = count + 1


def get_session_id(x_session_id: str = Header(..., alias="X-Session-Id")) -> str:
    """Identify which browser session a request belongs to.

    Every document is stored and searched scoped to this id so that
    different users sharing the same Qdrant collection and documents/
    folder never see or overwrite each other's uploads. Validated against
    a strict pattern because it is also used to build a filesystem path
    (DOCUMENTS_DIR / session_id) — an unvalidated header here would be a
    path traversal vector.
    """
    if not SESSION_ID_PATTERN.match(x_session_id):
        raise HTTPException(status_code=400, detail="En-tete X-Session-Id invalide.")
    return x_session_id

app = FastAPI(
    title="ResearchFlow AI API",
    description="Multi-agent RAG backend: document indexing, hybrid retrieval, "
    "research planning, writing and automated evaluation.",
    version="1.0.0",
)

# The React frontend runs on a different origin in production (e.g. a
# static host) than this API (e.g. Render); the browser needs CORS headers
# to call it directly. No cookies/credentials are used (sessions are
# identified by the X-Session-Id header, not a cookie), so allowing origins
# without allow_credentials is safe. Default "*" suits a public demo API
# with no secrets of its own; set ALLOWED_ORIGINS to restrict it.
ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Session-Id"],
)


# ==========================================
# SCHEMAS
# ==========================================

class AskRequest(BaseModel):
    question: str
    mode: str = "auto"
    selected_source: str | None = None


class IndexResponse(BaseModel):
    source: str
    chunks: int


# ==========================================
# HEALTH
# ==========================================

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# ==========================================
# DOCUMENTS
# ==========================================

@app.get("/sources")
def sources(session_id: str = Depends(get_session_id)) -> dict:
    return {"sources": get_indexed_sources(session_id)}


@app.post("/documents", response_model=IndexResponse)
async def upload_document(
    http_request: Request,
    file: UploadFile = File(...),
    session_id: str = Depends(get_session_id),
) -> IndexResponse:
    enforce_rate_limit(http_request)
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Seuls PDF et TXT sont acceptes.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Taille maximale : {MAX_UPLOAD_MB} Mo.")

    file_name = Path(file.filename).name
    session_dir = DOCUMENTS_DIR / session_id
    target = session_dir / file_name
    if target.exists():
        raise HTTPException(
            status_code=409,
            detail="Un fichier de ce nom existe deja. Renomme-le pour eviter l'ecrasement.",
        )

    session_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)

    try:
        # index_file is CPU-bound (embedding inference); running it inline
        # on this async def would block the event loop for every concurrent
        # request. run_in_threadpool offloads it like a sync def route would.
        chunk_count = await run_in_threadpool(index_file, target, session_id)
    except Exception as error:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Indexation echouee : {error}") from error

    return IndexResponse(source=file_name, chunks=chunk_count)


# ==========================================
# RESEARCH WORKFLOW
# ==========================================

@app.post("/ask")
def ask(request: AskRequest, http_request: Request, session_id: str = Depends(get_session_id)) -> dict:
    enforce_rate_limit(http_request)
    enforce_daily_ask_cap()
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La question est vide.")

    initial_state = {
        "question": request.question.strip(),
        "requested_mode": request.mode,
        "selected_source": request.selected_source,
        "session_id": session_id,
        "mode": "",
        "routing_note": "",
        "planner_status": "not_run",
        "plan_sub_questions": [],
        "plan_priority": None,
        "document_matches": [],
        "web_sources": [],
        "draft_answer": "",
        "final_answer": "",
        "evaluation_status": "not_run",
        "evaluation_valid": None,
        "evaluation_score": None,
        "evaluation_issues": [],
        "critic_llm_valid": None,
        "critic_llm_issues": [],
        "numeric_checked_claims": 0,
        "numeric_issues": [],
        "revision_count": 0,
    }

    try:
        result = graph.invoke(initial_state, config={"recursion_limit": 20})
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Workflow en erreur : {error}") from error

    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
