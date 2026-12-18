
from fastapi.testclient import TestClient

import api


client = TestClient(api.app)
HEADERS_A = {"X-Session-Id": "session-a"}
HEADERS_B = {"X-Session-Id": "session-b"}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_session_header_is_rejected():
    response = client.get("/sources")
    assert response.status_code == 422


def test_invalid_session_header_is_rejected():
    response = client.get("/sources", headers={"X-Session-Id": "../../etc/passwd"})
    assert response.status_code == 400


def test_sources_proxies_vector_store(monkeypatch):
    captured = {}

    def fake_get_indexed_sources(session_id):
        captured["session_id"] = session_id
        return ["rapport.pdf"]

    monkeypatch.setattr(api, "get_indexed_sources", fake_get_indexed_sources)
    response = client.get("/sources", headers=HEADERS_A)
    assert response.status_code == 200
    assert response.json() == {"sources": ["rapport.pdf"]}
    assert captured["session_id"] == "session-a"


def test_ask_rejects_empty_question():
    response = client.post("/ask", json={"question": "   ", "mode": "auto"}, headers=HEADERS_A)
    assert response.status_code == 400


def test_ask_returns_graph_result(monkeypatch):
    # The HTTP layer should be testable without ever calling Groq/Tavily;
    # graph.invoke is the one call that would otherwise require real keys.
    fake_result = {"final_answer": "reponse test", "mode": "document"}
    monkeypatch.setattr(api.graph, "invoke", lambda state, config=None: fake_result)

    response = client.post(
        "/ask", json={"question": "Une question ?", "mode": "document"}, headers=HEADERS_A
    )

    assert response.status_code == 200
    assert response.json() == fake_result


def test_ask_passes_session_id_into_graph_state(monkeypatch):
    captured = {}

    def fake_invoke(state, config=None):
        captured["session_id"] = state["session_id"]
        return {"final_answer": "ok"}

    monkeypatch.setattr(api.graph, "invoke", fake_invoke)
    client.post("/ask", json={"question": "Une question ?"}, headers=HEADERS_B)
    assert captured["session_id"] == "session-b"


def test_ask_translates_value_error_to_400(monkeypatch):
    def raise_value_error(state, config=None):
        raise ValueError("Mode inconnu.")

    monkeypatch.setattr(api.graph, "invoke", raise_value_error)
    response = client.post(
        "/ask", json={"question": "Une question ?", "mode": "auto"}, headers=HEADERS_A
    )
    assert response.status_code == 400


def test_ask_translates_unexpected_error_to_502(monkeypatch):
    def raise_runtime_error(state, config=None):
        raise RuntimeError("Groq indisponible")

    monkeypatch.setattr(api.graph, "invoke", raise_runtime_error)
    response = client.post(
        "/ask", json={"question": "Une question ?", "mode": "auto"}, headers=HEADERS_A
    )
    assert response.status_code == 502


def test_documents_rejects_unsupported_extension():
    response = client.post(
        "/documents",
        files={"file": ("notes.docx", b"contenu", "application/octet-stream")},
        headers=HEADERS_A,
    )
    assert response.status_code == 400


def test_documents_indexes_valid_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path)
    captured = {}

    def fake_index_file(path, session_id):
        captured["session_id"] = session_id
        return 3

    monkeypatch.setattr(api, "index_file", fake_index_file)

    response = client.post(
        "/documents",
        files={"file": ("rapport.txt", b"contenu de test", "text/plain")},
        headers=HEADERS_A,
    )

    assert response.status_code == 200
    assert response.json() == {"source": "rapport.txt", "chunks": 3}
    assert (tmp_path / "session-a" / "rapport.txt").exists()
    assert captured["session_id"] == "session-a"


def test_documents_rejects_duplicate_name_within_same_session(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path)
    (tmp_path / "session-a").mkdir()
    (tmp_path / "session-a" / "rapport.txt").write_text("deja present")

    response = client.post(
        "/documents",
        files={"file": ("rapport.txt", b"contenu", "text/plain")},
        headers=HEADERS_A,
    )

    assert response.status_code == 409


def test_different_sessions_can_reuse_the_same_filename(monkeypatch, tmp_path):
    # Regression test: documents used to be stored flat under DOCUMENTS_DIR,
    # so a second user uploading a file with the same name as an existing
    # one (from a different session) was wrongly rejected as a duplicate.
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path)
    (tmp_path / "session-a").mkdir()
    (tmp_path / "session-a" / "rapport.txt").write_text("session A")
    monkeypatch.setattr(api, "index_file", lambda path, session_id: 1)

    response = client.post(
        "/documents",
        files={"file": ("rapport.txt", b"contenu session B", "text/plain")},
        headers=HEADERS_B,
    )

    assert response.status_code == 200
    assert (tmp_path / "session-b" / "rapport.txt").exists()
