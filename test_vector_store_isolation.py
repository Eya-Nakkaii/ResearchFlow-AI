
import pytest

import vector_store


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    # get_client/get_collection are process-wide lru_cache singletons (by
    # design - see vector_store.py). For a clean test database we must
    # point LOCAL_DB_PATH elsewhere and reset the cache before and after,
    # or this test would reuse whatever embedded Qdrant instance another
    # test/process already opened.
    monkeypatch.setattr(vector_store, "LOCAL_DB_PATH", tmp_path / "qdrant_db")
    monkeypatch.setattr(vector_store, "QDRANT_URL", None)
    vector_store.get_client.cache_clear()
    vector_store.get_collection.cache_clear()
    yield
    vector_store.get_client.cache_clear()
    vector_store.get_collection.cache_clear()


def test_sessions_do_not_see_each_others_sources(isolated_db, tmp_path):
    doc_a = tmp_path / "doc_a.txt"
    doc_a.write_text("Le projet Atlas utilise un capteur infrarouge.")
    doc_b = tmp_path / "doc_b.txt"
    doc_b.write_text("Le projet Nova utilise un capteur ultrasonique.")

    vector_store.index_file(doc_a, session_id="user-a")
    vector_store.index_file(doc_b, session_id="user-b")

    assert vector_store.get_indexed_sources("user-a") == ["doc_a.txt"]
    assert vector_store.get_indexed_sources("user-b") == ["doc_b.txt"]


def test_search_is_scoped_to_the_requesting_session(isolated_db, tmp_path):
    # Identical content in both files: if isolation ever regresses to a
    # global search, this still returns both sources mixed together, so
    # the assertion actually exercises the session filter, not just a
    # coincidental content difference.
    shared_content = "Le capteur infrarouge Atlas detecte la chaleur a 400 metres."
    doc_a = tmp_path / "doc_a.txt"
    doc_a.write_text(shared_content)
    doc_b = tmp_path / "doc_b.txt"
    doc_b.write_text(shared_content)

    vector_store.index_file(doc_a, session_id="user-a")
    vector_store.index_file(doc_b, session_id="user-b")

    matches_a = vector_store.search_documents("capteur infrarouge Atlas", session_id="user-a")
    assert {match["source"] for match in matches_a} == {"doc_a.txt"}

    matches_b = vector_store.search_documents("capteur infrarouge Atlas", session_id="user-b")
    assert {match["source"] for match in matches_b} == {"doc_b.txt"}


def test_same_filename_in_different_sessions_do_not_collide(isolated_db, tmp_path):
    doc_a = tmp_path / "rapport.txt"
    doc_a.write_text("Contenu de la session A.")
    vector_store.index_file(doc_a, session_id="user-a")

    doc_b = tmp_path / "rapport_b.txt"
    doc_b.write_text("Contenu de la session B.")
    # Re-use the same on-disk filename as session A would use, by renaming
    # the file path's name before indexing it under a different session.
    renamed = tmp_path / "rapport.txt"
    renamed.write_text("Contenu de la session B.")
    vector_store.index_file(renamed, session_id="user-b")

    matches_a = vector_store.search_documents("Contenu", session_id="user-a", top_k=5)
    matches_b = vector_store.search_documents("Contenu", session_id="user-b", top_k=5)

    assert all("session A" in match["content"] for match in matches_a)
    assert all("session B" in match["content"] for match in matches_b)
