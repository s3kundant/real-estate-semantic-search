
import math


def validate_ranking(
    retrieved_ids,
    relevant_ids,
    k
):
    if k <= 0:
        raise ValueError(
            "k должен быть положительным."
        )

    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError(
            "Выдача содержит повторяющиеся документы."
        )

    if not relevant_ids:
        raise ValueError(
            "Список релевантных документов пуст."
        )


def precision_at_k(
    retrieved_ids,
    relevant_ids,
    k
):
    relevant = set(relevant_ids)

    validate_ranking(
        retrieved_ids,
        relevant,
        k
    )

    hits = sum(
        document_id in relevant
        for document_id in retrieved_ids[:k]
    )

    return hits / k


def recall_at_k(
    retrieved_ids,
    relevant_ids,
    k
):
    relevant = set(relevant_ids)

    validate_ranking(
        retrieved_ids,
        relevant,
        k
    )

    hits = sum(
        document_id in relevant
        for document_id in retrieved_ids[:k]
    )

    return hits / len(relevant)


def hit_rate_at_k(
    retrieved_ids,
    relevant_ids,
    k
):
    relevant = set(relevant_ids)

    validate_ranking(
        retrieved_ids,
        relevant,
        k
    )

    return float(
        any(
            document_id in relevant
            for document_id in retrieved_ids[:k]
        )
    )


def reciprocal_rank_at_k(
    retrieved_ids,
    relevant_ids,
    k
):
    relevant = set(relevant_ids)

    validate_ranking(
        retrieved_ids,
        relevant,
        k
    )

    for rank, document_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):
        if document_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids,
    relevant_ids,
    k
):
    relevant = set(relevant_ids)

    validate_ranking(
        retrieved_ids,
        relevant,
        k
    )

    dcg = sum(
        float(document_id in relevant)
        / math.log2(rank + 1)
        for rank, document_id in enumerate(
            retrieved_ids[:k],
            start=1
        )
    )

    ideal_count = min(
        len(relevant),
        k
    )

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            ideal_count + 1
        )
    )

    return dcg / idcg


def calculate_metrics(
    retrieved_ids,
    relevant_ids,
    cutoffs=(5, 10)
):
    metrics = {}

    for k in cutoffs:
        metrics[f"precision_at_{k}"] = (
            precision_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )
        )

        metrics[f"recall_at_{k}"] = (
            recall_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )
        )

        metrics[f"hit_rate_at_{k}"] = (
            hit_rate_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )
        )

        metrics[f"mrr_at_{k}"] = (
            reciprocal_rank_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )
        )

        metrics[f"ndcg_at_{k}"] = (
            ndcg_at_k(
                retrieved_ids,
                relevant_ids,
                k
            )
        )

    return metrics
