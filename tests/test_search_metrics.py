import math

import pytest

from search_metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
    calculate_metrics
)


@pytest.fixture
def ranking():
    return ["a", "x", "b", "y", "z"]


@pytest.fixture
def relevant():
    return ["a", "b", "c"]


def test_precision(ranking, relevant):
    assert precision_at_k(
        ranking, relevant, 5
    ) == pytest.approx(0.4)


def test_recall(ranking, relevant):
    assert recall_at_k(
        ranking, relevant, 5
    ) == pytest.approx(2 / 3)


def test_hit_rate(ranking, relevant):
    assert hit_rate_at_k(
        ranking, relevant, 5
    ) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank_at_k(
        ["x", "y", "a"], ["a"], 3
    ) == pytest.approx(1 / 3)


def test_ndcg(ranking, relevant):
    expected = (
        (1 + 1 / math.log2(4))
        / (1 + 1 / math.log2(3) + 1 / math.log2(4))
    )

    assert ndcg_at_k(
        ranking, relevant, 5
    ) == pytest.approx(expected)


def test_perfect_ndcg():
    assert ndcg_at_k(
        ["a", "b", "c"],
        ["a", "b", "c"],
        3
    ) == pytest.approx(1.0)


def test_empty_ranking(relevant):
    metrics = calculate_metrics(
        [],
        relevant
    )

    assert all(
        value == 0
        for value in metrics.values()
    )


def test_invalid_cutoff():
    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], 0)


def test_duplicate_results():
    with pytest.raises(ValueError):
        precision_at_k(
            ["a", "a"], ["a"], 2
        )


def test_empty_relevance():
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 5)