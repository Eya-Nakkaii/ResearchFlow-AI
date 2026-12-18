
from functools import lru_cache

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def load_reranker() -> CrossEncoder:
    return CrossEncoder(MODEL_NAME, device="cpu")


def rerank(question: str, matches: list[dict], top_k: int) -> list[dict]:
    """Reorder retrieved chunks by actual relevance to the question.

    Vector search ranks by embedding distance, which is a proxy for
    relevance. A cross-encoder scores (question, passage) pairs jointly
    and is more accurate at the cost of extra latency, so it only runs
    on the small candidate set already shortlisted by the vector store.
    """
    if not matches:
        return matches

    model = load_reranker()
    pairs = [(question, match["content"]) for match in matches]
    scores = model.predict(pairs)

    ranked = sorted(zip(matches, scores), key=lambda item: item[1], reverse=True)
    reranked = []
    for match, score in ranked[:top_k]:
        reranked.append({**match, "rerank_score": float(score)})
    return reranked
