
import os
import sys
import uuid
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from rag_prepare import load_documents, load_document, split_into_chunks
from embeddings import load_embedding_model

load_dotenv()


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
LOCAL_DB_PATH = BASE_DIR / "qdrant_db"
COLLECTION_NAME = "researchflow_documents"
EMBEDDING_DIM = 384  # paraphrase-multilingual-MiniLM-L12-v2 output size
TOP_K = 5
BATCH_SIZE = 100
CLI_SESSION_ID = "cli-local"

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


# ==========================================
# 2. QDRANT
# ==========================================

@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    # Cached: one shared client per process avoids reopening the local
    # embedded database (or reconnecting to the cloud cluster) on every call.
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    # No QDRANT_URL configured (local dev, tests, CI): fall back to an
    # embedded on-disk Qdrant instance, no external account required.
    return QdrantClient(path=str(LOCAL_DB_PATH))


@lru_cache(maxsize=1)
def get_collection() -> str:
    client = get_client()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    # Qdrant Cloud (unlike the embedded local fallback) refuses to filter on
    # a payload field that has no index ("Index required but not found"), so
    # every field scoped_filter() can match on needs one created up front.
    existing_fields = client.get_collection(COLLECTION_NAME).payload_schema
    for field in ("session_id", "source"):
        if field not in existing_fields:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
    return COLLECTION_NAME


def scoped_filter(session_id: str, source: str | None = None) -> Filter:
    """Qdrant filter restricted to one session, and optionally to one
    document within that session.

    Every indexed chunk carries a session_id. Without this filter on every
    query/listing/delete, one browser session could retrieve or overwrite
    documents uploaded by a completely different user sharing the same
    Qdrant collection.
    """
    must = [FieldCondition(key="session_id", match=MatchValue(value=session_id))]
    if source is not None:
        must.append(FieldCondition(key="source", match=MatchValue(value=source)))
    return Filter(must=must)


def point_id(session_id: str, source: str, chunk_number: int) -> str:
    # Qdrant point ids must be an unsigned int or a UUID - arbitrary
    # strings are rejected. uuid5 keeps the id deterministic from
    # (session, file, chunk index), so re-indexing the same file in the
    # same session always maps to the same points instead of appending
    # duplicates that only a separate delete step would catch.
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{session_id}:{source}:{chunk_number}"))


# ==========================================
# 3. PREPARATION DES CHUNKS
# ==========================================

def prepare_chunks(chunks: list[dict], session_id: str):
    texts = [chunk["content"] for chunk in chunks]
    payloads = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_number": chunk["chunk_number"],
            "session_id": session_id,
            "content": chunk["content"],
        }
        for chunk in chunks
    ]

    model = load_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return payloads, vectors


def add_points(client, collection, ids, payloads, vectors):
    points = [
        PointStruct(id=pid, vector=vector.tolist(), payload=payload)
        for pid, vector, payload in zip(ids, vectors, payloads)
    ]
    for start in range(0, len(points), BATCH_SIZE):
        client.upsert(collection_name=collection, points=points[start:start + BATCH_SIZE])


# ==========================================
# 4. AJOUTER UN DOCUMENT SANS TOUT EFFACER
# ==========================================

def index_file(file_path: Path, session_id: str = CLI_SESSION_ID) -> int:
    file_path = Path(file_path)
    documents = load_document(file_path)
    chunks = split_into_chunks(documents)

    if not chunks:
        raise ValueError(
            "Aucun texte exploitable. Les PDF scannes peuvent necessiter un OCR."
        )

    print(f"\nIndexation de {file_path.name} : {len(chunks)} chunks")
    payloads, vectors = prepare_chunks(chunks, session_id)
    client = get_client()
    collection = get_collection()

    # Re-indexing the same file can produce fewer chunks than before (e.g.
    # the file was edited); deleting first avoids leaving stale leftover
    # points from the previous version around.
    client.delete(
        collection_name=collection,
        points_selector=scoped_filter(session_id, source=file_path.name),
    )

    ids = [point_id(session_id, file_path.name, i) for i in range(len(chunks))]
    add_points(client, collection, ids, payloads, vectors)

    print("\n=== FICHIER INDEXE ===")
    print("Document :", file_path.name)
    print("Chunks ajoutes :", len(chunks))
    return len(chunks)


# ==========================================
# 5. RECONSTRUCTION COMPLETE (OPTIONNELLE)
# ==========================================

def index_documents():
    documents = load_documents()
    chunks = split_into_chunks(documents)

    if not chunks:
        print("Aucun chunk disponible.")
        return

    print(f"Chunks a indexer : {len(chunks)}")
    payloads, vectors = prepare_chunks(chunks, CLI_SESSION_ID)
    client = get_client()

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )
    get_collection.cache_clear()
    collection = get_collection()

    ids = [point_id(CLI_SESSION_ID, "bulk-reindex", i) for i in range(len(chunks))]
    add_points(client, collection, ids, payloads, vectors)
    print("\n=== INDEXATION TERMINEE ===")


# ==========================================
# 6. LISTER LES DOCUMENTS INDEXES
# ==========================================

def get_indexed_sources(session_id: str = CLI_SESSION_ID) -> list[str]:
    client = get_client()
    collection = get_collection()

    sources = set()
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            scroll_filter=scoped_filter(session_id),
            with_payload=True,
            with_vectors=False,
            limit=256,
            offset=next_offset,
        )
        for point in points:
            if point.payload and "source" in point.payload:
                sources.add(point.payload["source"])
        if next_offset is None:
            break
    return sorted(sources)


# ==========================================
# 7. RECHERCHE : TOUS OU UN SEUL DOCUMENT
# ==========================================

def search_documents(
    question: str,
    top_k: int = TOP_K,
    selected_source: str | None = None,
    session_id: str = CLI_SESSION_ID,
) -> list[dict]:
    """Recherche semantique restreinte a une session, et optionnellement
    a un document choisi dans cette session.

    selected_source=None : tous les documents de la session.
    selected_source="rapport.pdf" : uniquement les chunks de ce PDF.
    """
    if top_k < 1:
        raise ValueError("top_k doit etre superieur ou egal a 1.")

    client = get_client()
    collection = get_collection()
    where_filter = scoped_filter(session_id, source=selected_source)

    available_count = client.count(
        collection_name=collection, count_filter=where_filter, exact=True
    ).count
    if available_count == 0:
        if selected_source:
            print(f"Aucun passage indexe pour : {selected_source}")
        else:
            print("Aucun document indexe pour cette session.")
        return []

    model = load_embedding_model()
    question_vector = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    candidate_count = min(max(top_k * 3, 10), available_count)

    response = client.query_points(
        collection_name=collection,
        query=question_vector.tolist(),
        query_filter=where_filter,
        limit=candidate_count,
        with_payload=True,
    )

    # No per-page cap here: a document search test caught this returning at
    # most 2 chunks *total* for any TXT file (which is always one logical
    # "page 0"), silently dropping legitimate matches as soon as chunking
    # became finer-grained. Page diversity, if wanted, belongs in the
    # caller that aggregates across multiple queries (graph_hybrid.py),
    # not in this single-query retrieval function.
    matches = [
        {
            "source": point.payload["source"],
            "page": point.payload["page"],
            "chunk_number": point.payload["chunk_number"],
            "content": point.payload["content"],
            # Qdrant's COSINE score is a similarity (higher = better);
            # converted to a distance (lower = better) so the rest of
            # the app (MAX_DOCUMENT_DISTANCE threshold, reranker input)
            # keeps the same convention it used with ChromaDB.
            "distance": 1 - point.score,
        }
        for point in response.points[:top_k]
    ]

    return matches


# ==========================================
# 8. TERMINAL
# ==========================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Commandes :")
        print("python vector_store.py index")
        print("python vector_store.py search")
        print("python vector_store.py add documents/fichier.pdf")

    elif sys.argv[1] == "index":
        index_documents()

    elif sys.argv[1] == "add":
        if len(sys.argv) < 3:
            print("Indique le chemin du fichier.")
        else:
            index_file(Path(sys.argv[2]))

    elif sys.argv[1] == "search":
        question = input("\nPose ta question : ").strip()
        if not question:
            print("Question vide.")
            raise SystemExit(1)

        print("Documents disponibles :", get_indexed_sources())
        selected = input("Document exact (Entree = tous) : ").strip() or None
        matches = search_documents(question, selected_source=selected)
        print("\n=== PASSAGES RETROUVES ===")
        for i, match in enumerate(matches, start=1):
            print(f"\n--- Resultat {i} ---")
            print("Source :", match["source"])
            print("Page :", match["page"])
            print("Distance :", round(match["distance"], 3))
            print("Contenu :", match["content"][:500])
    else:
        print("Commande inconnue.")
