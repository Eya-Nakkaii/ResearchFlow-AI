
import os
import re
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from graph_hybrid import graph
from rag_prepare import DOCUMENTS_DIR
from vector_store import get_indexed_sources, index_file

MAX_UPLOAD_MB = 20
ALLOWED_EXTENSIONS = {".pdf", ".txt"}
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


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
    file: UploadFile = File(...),
    session_id: str = Depends(get_session_id),
) -> IndexResponse:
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
def ask(request: AskRequest, session_id: str = Depends(get_session_id)) -> dict:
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
