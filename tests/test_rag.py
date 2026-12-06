import pytest

from query_filters import SearchFilters

from rag_pipeline import (
    RAGPipeline,
    build_context,
    validate_recommendations,
    render_answer
)


@pytest.fixture
def listing():
    return {
        "id": "test_001",
        "rank": 1,
        "score": 0.85,
        "text": "Apartment with swimming pool",
        "metadata": {
            "title": "Modern apartment",
            "body": "Apartment with swimming pool",
            "price": 1200,
            "city": "Austin",
            "state": "TX",
            "bedrooms": 2,
            "bathrooms": None,
            "square_feet": 950,
            "amenities": ["pool"],
            "pets_allowed": [],
            "fee": None
        }
    }


def test_context(listing):
    context = build_context([listing])

    assert context[0]["id"] == listing["id"]
    assert context[0]["price"] == 1200
    assert "bathrooms" not in context[0]
    assert "pets_allowed" not in context[0]


def test_valid_recommendation(listing):
    generated = {
        "recommendations": [
            {
                "id": "test_001",
                "highlights": [
                    "price",
                    "amenities"
                ]
            }
        ]
    }

    recommendations, errors = (
        validate_recommendations(
            generated,
            [listing],
            SearchFilters(max_price=1500)
        )
    )

    assert len(recommendations) == 1
    assert errors == []


def test_unknown_source(listing):
    generated = {
        "recommendations": [
            {
                "id": "invented_id",
                "highlights": ["price"]
            }
        ]
    }

    recommendations, errors = (
        validate_recommendations(
            generated,
            [listing],
            SearchFilters()
        )
    )

    assert recommendations == []
    assert errors


def test_unknown_characteristic(listing):
    generated = {
        "recommendations": [
            {
                "id": "test_001",
                "highlights": [
                    "price",
                    "bathrooms"
                ]
            }
        ]
    }

    recommendations, errors = (
        validate_recommendations(
            generated,
            [listing],
            SearchFilters()
        )
    )

    assert recommendations[0]["highlights"] == [
        "price"
    ]

    assert errors


def test_filter_violation(listing):
    generated = {
        "recommendations": [
            {
                "id": "test_001",
                "highlights": ["price"]
            }
        ]
    }

    recommendations, errors = (
        validate_recommendations(
            generated,
            [listing],
            SearchFilters(max_price=1000)
        )
    )

    assert recommendations == []
    assert errors


def test_duplicate_recommendations(listing):
    recommendation = {
        "id": "test_001",
        "highlights": ["price"]
    }

    generated = {
        "recommendations": [
            recommendation,
            recommendation
        ]
    }

    recommendations, errors = (
        validate_recommendations(
            generated,
            [listing],
            SearchFilters()
        )
    )

    assert len(recommendations) == 1
    assert errors


class FakeSearchEngine:

    def __init__(self, results):
        self.results = results

    def search(self, **kwargs):
        return self.results


class FakeLLM:

    model = "test-model"

    def __init__(self):
        self.calls = 0

    def generate(self, messages, schema):
        self.calls += 1

        return {
            "result": {
                "recommendations": [
                    {
                        "id": "test_001",
                        "highlights": [
                            "price",
                            "bedrooms",
                            "amenities"
                        ]
                    }
                ]
            },
            "prompt_tokens": 100,
            "completion_tokens": 20
        }


def test_complete_rag_pipeline(listing):
    llm = FakeLLM()

    pipeline = RAGPipeline(
        search_engine=FakeSearchEngine(
            [listing]
        ),
        llm=llm
    )

    result = pipeline.answer(
        "Квартира с бассейном до 1500 долларов"
    )

    assert result["status"] == "ok"
    assert result["generation_valid"] is True
    assert result["language"] == "ru"
    assert result["llm_called"] is True

    assert result["context_ids"] == [
        "test_001"
    ]

    assert "[ID: test_001]" in result["answer"]
    assert "$1,200.00" in result["answer"]
    assert llm.calls == 1


def test_empty_context_skips_llm():
    llm = FakeLLM()

    pipeline = RAGPipeline(
        search_engine=FakeSearchEngine([]),
        llm=llm
    )

    result = pipeline.answer(
        "Найди квартиру",
        filters=SearchFilters(max_price=0)
    )

    assert result["status"] == "no_candidates"
    assert result["recommendations"] == []
    assert result["llm_called"] is False
    assert llm.calls == 0


def test_english_empty_answer():
    answer = render_answer(
        [],
        "en",
        "no_candidates"
    )

    assert "No historical listings" in answer


def test_empty_query():
    pipeline = RAGPipeline(
        search_engine=FakeSearchEngine([]),
        llm=FakeLLM()
    )

    with pytest.raises(ValueError):
        pipeline.answer(" ")