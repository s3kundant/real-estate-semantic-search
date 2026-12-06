import pytest

from query_filters import (
    SearchFilters,
    parse_query_filters,
    resolve_filters,
    matches_filters,
    get_eligible_indices,
    rank_positions
)


@pytest.fixture
def document():
    return {
        "id": "test_001",
        "metadata": {
            "price": 1200,
            "bedrooms": 2,
            "bathrooms": 1.5,
            "square_feet": 950,
            "city": "Austin",
            "state": "TX",
            "amenities": ["pool", "parking"],
            "pets_allowed": ["dogs"]
        }
    }


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Квартира до 1500 долларов", 1500),
        ("Apartment under $2000", 2000),
        ("Apartment up to 1,500 USD", 1500),
        ("Квартира не дороже 1200 долларов", 1200)
    ]
)
def test_max_price_parsing(query, expected):
    filters = parse_query_filters(query)

    assert filters.max_price == expected


def test_min_price_parsing():
    filters = parse_query_filters(
        "Apartment at least 1000 USD"
    )

    assert filters.min_price == 1000


def test_bedrooms_parsing():
    filters = parse_query_filters(
        "Apartment with exactly 2 bedrooms"
    )

    assert filters.bedrooms == 2


def test_explicit_filter_priority():
    filters = resolve_filters(
        "Квартира до 1500 долларов",
        explicit=SearchFilters(
            max_price=2000
        )
    )

    assert filters.max_price == 2000


def test_disabled_auto_filters():
    filters = resolve_filters(
        "Квартира до 1500 долларов",
        auto_filters=False
    )

    assert filters.max_price is None


def test_combined_filters(document):
    filters = SearchFilters(
        min_price=1000,
        max_price=1500,
        bedrooms=2,
        min_bathrooms=1,
        min_area=900,
        city="austin",
        state="tx",
        amenities=("pool", "parking"),
        pets=("dogs",)
    )

    assert matches_filters(
        document,
        filters
    )


@pytest.mark.parametrize(
    "filters",
    [
        SearchFilters(max_price=1000),
        SearchFilters(bedrooms=3),
        SearchFilters(min_area=1000),
        SearchFilters(city="Dallas"),
        SearchFilters(state="CA"),
        SearchFilters(amenities=("gym",)),
        SearchFilters(pets=("cats",))
    ]
)
def test_nonmatching_filters(document, filters):
    assert not matches_filters(
        document,
        filters
    )


def test_missing_metadata(document):
    document["metadata"]["bedrooms"] = None

    assert not matches_filters(
        document,
        SearchFilters(bedrooms=2)
    )


def test_unknown_pet_policy(document):
    document["metadata"]["pets_allowed"] = []

    assert not matches_filters(
        document,
        SearchFilters(pets=("dogs",))
    )


def test_invalid_price_range():
    with pytest.raises(ValueError):
        SearchFilters(
            min_price=2000,
            max_price=1000
        )


def test_negative_price():
    with pytest.raises(ValueError):
        SearchFilters(max_price=-100)


def test_nonfinite_price():
    with pytest.raises(ValueError):
        SearchFilters(max_price=float("inf"))


def test_eligible_indices(document):
    documents = [document]

    indices = get_eligible_indices(
        documents,
        SearchFilters(max_price=1500)
    )

    assert indices.tolist() == [0]


def test_ranking_with_filter():
    indices = rank_positions(
        scores=[0.1, 0.9, 0.5],
        eligible_indices=[0, 2],
        top_k=2
    )

    assert indices.tolist() == [2, 0]


def test_zero_scores_excluded():
    indices = rank_positions(
        scores=[0.0, 0.9, 0.0],
        eligible_indices=[0, 1, 2],
        top_k=3,
        positive_only=True
    )

    assert indices.tolist() == [1]