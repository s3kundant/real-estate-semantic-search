import numpy as np
import pytest

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from tfidf_search import TfidfSearch

from bm25_search import (
    BM25Search,
    create_bm25_matrix
)

from hybrid_search import (
    HybridSearch,
    reciprocal_rank_fusion
)

from query_filters import SearchFilters


@pytest.fixture
def documents():
    return [
        {
            "id": "a",
            "text": "apartment swimming pool parking",
            "metadata": {"price": 1200}
        },
        {
            "id": "b",
            "text": "apartment garden balcony",
            "metadata": {"price": 900}
        },
        {
            "id": "c",
            "text": "luxury swimming pool gym",
            "metadata": {"price": 2500}
        }
    ]


def test_tfidf_search(documents):
    vectorizer = TfidfVectorizer(
        dtype=np.float32
    )

    matrix = vectorizer.fit_transform(
        [document["text"] for document in documents]
    )

    engine = TfidfSearch(
        documents,
        vectorizer,
        matrix
    )

    results = engine.search(
        "swimming pool parking",
        top_k=2
    )

    assert results[0]["id"] == "a"

    assert all(
        0 <= item["score"] <= 1
        for item in results
    )


@pytest.fixture
def bm25_engine(documents):
    vectorizer = CountVectorizer(
        dtype=np.float32
    )

    counts = vectorizer.fit_transform(
        [document["text"] for document in documents]
    )

    matrix, _ = create_bm25_matrix(
        counts
    )

    return BM25Search(
        documents,
        vectorizer,
        matrix
    )


def test_bm25_search(bm25_engine):
    results = bm25_engine.search(
        "parking",
        top_k=3
    )

    assert len(results) == 1
    assert results[0]["id"] == "a"
    assert results[0]["score"] > 0


def test_unknown_query(bm25_engine):
    assert bm25_engine.search(
        "zzzxxyyqqq"
    ) == []


def test_invalid_top_k(bm25_engine):
    with pytest.raises(ValueError):
        bm25_engine.search(
            "apartment",
            top_k=0
        )


def test_rrf():
    scores = reciprocal_rank_fusion(
        [[0, 1, 2], [1, 3, 0]]
    )

    assert scores[1] > scores[0]

    assert scores[1] == pytest.approx(
        1 / 62 + 1 / 61
    )


def test_rrf_duplicates():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[0, 0, 1]]
        )


class FakeSemanticSearch:

    def __init__(self, documents):
        self.documents = documents

    def get_scores(self, query):
        return np.array(
            [0.8, 0.2, 0.95],
            dtype=np.float32
        )


def test_hybrid_search(
    documents,
    bm25_engine
):
    engine = HybridSearch(
        bm25=bm25_engine,
        semantic=FakeSemanticSearch(documents)
    )

    results = engine.search(
        query="swimming pool",
        top_k=3,
        filters=SearchFilters(
            max_price=1500
        ),
        rerank=False
    )

    assert results

    assert all(
        item["metadata"]["price"] <= 1500
        for item in results
    )

    assert "c" not in {
        item["id"]
        for item in results
    }

    assert len(results) == len({
        item["id"]
        for item in results
    })


def test_hybrid_empty_results(
    documents,
    bm25_engine
):
    engine = HybridSearch(
        bm25=bm25_engine,
        semantic=FakeSemanticSearch(documents)
    )

    results = engine.search(
        query="apartment",
        filters=SearchFilters(
            max_price=0
        )
    )

    assert results == []