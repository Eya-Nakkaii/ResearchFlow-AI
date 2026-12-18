
import pytest

import vector_store
from reranker import rerank


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    # Same pattern as test_vector_store_isolation.py - get_client/get_collection
    # are process-wide lru_cache singletons.
    monkeypatch.setattr(vector_store, "LOCAL_DB_PATH", tmp_path / "qdrant_db")
    monkeypatch.setattr(vector_store, "QDRANT_URL", None)
    vector_store.get_client.cache_clear()
    vector_store.get_collection.cache_clear()
    yield
    vector_store.get_client.cache_clear()
    vector_store.get_collection.cache_clear()


MULTI_SENSOR_REPORT = (
    "Rapport trimestriel - Usine Atlas.\n\n"
    "Le capteur thermique Atlas-7 surveille le moteur principal de la ligne B. "
    "Son taux de disponibilite sur le dernier trimestre est de 96 pourcent. "
    "La maintenance preventive de Atlas-7 est planifiee tous les 45 jours.\n\n"
    "Le capteur vibratoire Nova-3 surveille le roulement de la ligne C. "
    "Son taux de disponibilite est de 89 pourcent, en baisse de 4 points "
    "par rapport au trimestre precedent. Nova-3 necessite une inspection "
    "urgente avant la prochaine periode de forte charge.\n\n"
    "Le capteur acoustique Delta-2 surveille le compresseur de la ligne A. "
    "Son taux de disponibilite est de 99 pourcent, le meilleur de l'usine. "
    "Aucune maintenance corrective n'a ete necessaire ce trimestre.\n\n"
    "Recommandation generale : prioriser l'inspection du roulement de la "
    "ligne C avant la prochaine periode de forte charge industrielle.\n"
)


def search_and_rerank(question, top_k=3):
    raw = vector_store.search_documents(question, top_k=8, session_id="diag")
    return rerank(question, raw, top_k=top_k)


@pytest.mark.parametrize(
    "question,must_contain",
    [
        # Paraphrased, not keyword-matched to the source text - this is the
        # bar a real "best RAG" claim has to clear, not just exact-term recall.
        ("Quel est le pourcentage de disponibilite du capteur qui surveille le roulement ?", "89"),
        ("Quel capteur est le plus fiable dans l'usine ?", "Delta-2"),
        ("A quelle frequence entretient-on le capteur de la ligne B ?", "45 jours"),
        ("Quel equipement necessite une intervention urgente ?", "Nova-3"),
    ],
)
def test_paraphrased_question_retrieves_the_right_sensor(isolated_db, tmp_path, question, must_contain):
    doc = tmp_path / "rapport.txt"
    doc.write_text(MULTI_SENSOR_REPORT, encoding="utf-8")
    vector_store.index_file(doc, session_id="diag")

    reranked = search_and_rerank(question)

    assert reranked, "aucun resultat retourne"
    assert must_contain.lower() in reranked[0]["content"].lower()


def test_a_txt_file_is_not_capped_at_two_chunks_total(isolated_db, tmp_path):
    # Regression test: search_documents used to drop any chunk past the
    # 2nd one sharing the same (source, page) key. A TXT file is always a
    # single logical page, so this silently discarded every chunk beyond
    # the first two, however relevant, as soon as chunking got finer.
    doc = tmp_path / "rapport.txt"
    doc.write_text(MULTI_SENSOR_REPORT, encoding="utf-8")
    vector_store.index_file(doc, session_id="diag")

    matches = vector_store.search_documents(
        "capteurs de l'usine", top_k=8, session_id="diag"
    )
    assert len(matches) >= 3
