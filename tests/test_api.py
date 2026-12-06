import numpy as np
import pytest

from fastapi.testclient import TestClient

import api


@pytest.fixture
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200

    assert response.json()[
        "historical_data"
    ] is True


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_openapi(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/search" in paths
    assert "/rag" in paths
    assert "/metrics" in paths


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "apartment", "top_k": 0},
        {"query": "apartment", "top_k": 51},
        {"query": "apartment", "mode": "unknown"},
        {
            "query": "apartment",
            "filters": {"max_price": -100}
        },
        {
            "query": "apartment",
            "filters": {
                "min_price": 2000,
                "max_price": 1000
            }
        }
    ]
)
def test_invalid_search_request(
    client,
    payload
):
    response = client.post(
        "/search",
        json=payload
    )

    assert response.status_code == 422


def test_invalid_rag_language(client):
    response = client.post(
        "/rag",
        json={
            "query": "apartment",
            "language": "invalid"
        }
    )

    assert response.status_code == 422


class FakeSearch:

    documents = [
        {
            "id": "a",
            "text": "apartment with pool",
            "metadata": {"price": 1200}
        },
        {
            "id": "b",
            "text": "luxury apartment",
            "metadata": {"price": 2500}
        }
    ]

    def get_scores(self, query):
        return np.array(
            [0.5, 0.9],
            dtype=np.float32
        )


def test_search_endpoint(
    client,
    monkeypatch
):
    monkeypatch.setattr(
        api,
        "get_tfidf_engine",
        lambda: FakeSearch()
    )

    response = client.post(
        "/search",
        json={
            "query": "apartment",
            "mode": "tfidf",
            "top_k": 5,
            "filters": {
                "max_price": 1500
            }
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["count"] == 1
    assert result["results"][0]["id"] == "a"


def test_empty_search(
    client,
    monkeypatch
):
    monkeypatch.setattr(
        api,
        "get_tfidf_engine",
        lambda: FakeSearch()
    )

    response = client.post(
        "/search",
        json={
            "query": "apartment",
            "mode": "tfidf",
            "filters": {
                "max_price": 0
            }
        }
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


class FakeHybrid:

    def search(self, **kwargs):
        return []


def test_rag_empty_context(
    client,
    monkeypatch
):
    monkeypatch.setattr(
        api,
        "get_search_engine",
        lambda: FakeHybrid()
    )

    monkeypatch.setattr(
        api,
        "get_llm_client",
        lambda: type(
            "FakeLLM",
            (),
            {"model": "test-model"}
        )()
    )

    response = client.post(
        "/rag",
        json={
            "query": "Квартира",
            "filters": {
                "max_price": 0
            }
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "no_candidates"
    assert result["llm_called"] is False