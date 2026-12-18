
from fastapi.testclient import TestClient

import api


client = TestClient(api.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_sources_proxies_vector_store(monkeypatch):
    monkeypatch.setattr(api, "get_indexed_sources", lambda: ["rapport.pdf"])
    response = client.get("/sources")
    assert response.status_code == 200
    assert response.json() == {"sources": ["rapport.pdf"]}


def test_ask_rejects_empty_question():
    response = client.post("/ask", json={"question": "   ", "mode": "auto"})
    assert response.status_code == 400


def test_ask_returns_graph_result(monkeypatch):
    # The HTTP layer should be testable without ever calling Groq/Tavily;
    # graph.invoke is the one call that would otherwise require real keys.
    fake_result = {"final_answer": "reponse test", "mode": "document"}
    monkeypatch.setattr(api.graph, "invoke", lambda state, config=None: fake_result)

    response = client.post("/ask", json={"question": "Une question ?", "mode": "document"})

    assert response.status_code == 200
    assert response.json() == fake_result


def test_ask_translates_value_error_to_400(monkeypatch):
    def raise_value_error(state, config=None):
        raise ValueError("Mode inconnu.")

    monkeypatch.setattr(api.graph, "invoke", raise_value_error)
    response = client.post("/ask", json={"question": "Une question ?", "mode": "auto"})
    assert response.status_code == 400


def test_ask_translates_unexpected_error_to_502(monkeypatch):
    def raise_runtime_error(state, config=None):
        raise RuntimeError("Groq indisponible")

    monkeypatch.setattr(api.graph, "invoke", raise_runtime_error)
    response = client.post("/ask", json={"question": "Une question ?", "mode": "auto"})
    assert response.status_code == 502


def test_documents_rejects_unsupported_extension():
    response = client.post(
        "/documents",
        files={"file": ("notes.docx", b"contenu", "application/octet-stream")},
    )
    assert response.status_code == 400


def test_documents_indexes_valid_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path)
    monkeypatch.setattr(api, "index_file", lambda path: 3)

    response = client.post(
        "/documents",
        files={"file": ("rapport.txt", b"contenu de test", "text/plain")},
    )

    assert response.status_code == 200
    assert response.json() == {"source": "rapport.txt", "chunks": 3}
    assert (tmp_path / "rapport.txt").exists()


def test_documents_rejects_duplicate_name(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DOCUMENTS_DIR", tmp_path)
    (tmp_path / "rapport.txt").write_text("deja present")

    response = client.post(
        "/documents",
        files={"file": ("rapport.txt", b"contenu", "text/plain")},
    )

    assert response.status_code == 409
