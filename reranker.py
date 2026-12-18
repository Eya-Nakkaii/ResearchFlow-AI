
from functools import lru_cache

from sentence_transformers import CrossEncoder

# Writer answers are in French and documents are mostly French; an
# English-only MS MARCO cross-encoder (the common default) misjudges French
# relevance - verified directly: it scored the one sentence that actually
# answers an urgency question *lowest* of three candidates, while this
# multilingual model (also MS MARCO-trained, but on multilingual data)
# scored it highest, as it should be.
MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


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
