"""API endpoint tests."""


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 5  # seed documents


def test_root_describes_service(client):
    body = client.get("/").json()
    assert body["service"] == "RAG Document Q&A API"
    assert "no LLM" in body["answer_mode"]


def test_list_seed_documents(client):
    response = client.get("/documents")
    assert response.status_code == 200
    titles = [doc["title"] for doc in response.json()]
    assert "FastAPI Overview" in titles
    assert all(doc["chunk_count"] >= 1 for doc in response.json())


def test_add_document_indexes_it(client):
    payload = {
        "title": "Kubernetes Notes",
        "text": (
            "Kubernetes orchestrates containers across a cluster of machines. "
            "Pods are the smallest deployable units in Kubernetes, and services "
            "expose pods to network traffic. Deployments manage rolling updates "
            "and rollbacks of containerised applications."
        ),
        "source": "notes.md",
    }
    response = client.post("/documents", json=payload)
    assert response.status_code == 201
    created = response.json()
    assert created["title"] == "Kubernetes Notes"
    assert created["chunk_count"] >= 1

    ask = client.post("/ask", json={"question": "What are pods in Kubernetes?"})
    assert ask.status_code == 200
    body = ask.json()
    assert body["grounded"] is True
    assert any(s["document_title"] == "Kubernetes Notes" for s in body["sources"])


def test_add_document_validation(client):
    # Text too short.
    response = client.post("/documents", json={"title": "X", "text": "short"})
    assert response.status_code == 422
    # Missing title.
    response = client.post("/documents", json={"text": "x" * 50})
    assert response.status_code == 422


def test_ask_returns_cited_answer(client):
    response = client.post("/ask", json={"question": "What is FastAPI used for?"})
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert "FastAPI" in body["answer"]
    assert body["sources"]
    top = body["sources"][0]
    assert top["document_title"] == "FastAPI Overview"
    assert 0 < top["score"] <= 1
    assert top["passage"]


def test_ask_about_rag(client):
    body = client.post(
        "/ask", json={"question": "How does retrieval-augmented generation reduce hallucination?"}
    ).json()
    assert body["grounded"] is True
    assert any("RAG" in s["document_title"] or "Retrieval" in s["document_title"] for s in body["sources"])


def test_ask_irrelevant_question_is_not_grounded(client):
    body = client.post(
        "/ask", json={"question": "What is the best recipe for chocolate soufflé?"}
    ).json()
    assert body["grounded"] is False
    assert body["sources"] == []
    assert "could not find" in body["answer"]


def test_ask_top_k_limits_sources(client):
    body = client.post(
        "/ask", json={"question": "Python backend APIs and machine learning", "top_k": 1}
    ).json()
    assert len(body["sources"]) <= 1


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question?", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "valid question?", "top_k": 99}).status_code == 422


def test_delete_document(client):
    docs = client.get("/documents").json()
    target = docs[0]
    assert client.delete(f"/documents/{target['id']}").status_code == 204
    remaining_ids = [d["id"] for d in client.get("/documents").json()]
    assert target["id"] not in remaining_ids


def test_delete_missing_document_404(client):
    assert client.delete("/documents/999999").status_code == 404


def test_stats(client):
    body = client.get("/stats").json()
    assert body["document_count"] >= 5
    assert body["chunk_count"] >= body["document_count"]
    assert body["vocabulary_size"] > 100
    assert body["total_characters"] > 0
    assert "TF-IDF" in body["retrieval"]


def test_empty_store_ask_and_stats(empty_client):
    body = empty_client.post("/ask", json={"question": "What is Python?"}).json()
    assert body["grounded"] is False
    assert body["sources"] == []
    stats = empty_client.get("/stats").json()
    assert stats["document_count"] == 0
    assert stats["chunk_count"] == 0
    assert empty_client.get("/documents").json() == []
