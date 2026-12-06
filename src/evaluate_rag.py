
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json

import pandas as pd

from config import (
    DOCUMENTS_PATH,
    REPORTS_DIR
)

from build_benchmark import BENCHMARK_PATH

from build_documents import calculate_sha256

from query_filters import (
    SearchFilters,
    matches_filters
)

from rag_pipeline import RAGPipeline


REPORT_PATH = REPORTS_DIR / "rag"


def load_cases():
    with open(
        BENCHMARK_PATH,
        encoding="utf-8"
    ) as file:
        benchmark = json.load(file)

    if benchmark["documents_sha256"] != calculate_sha256(
        DOCUMENTS_PATH
    ):
        raise ValueError(
            "Корпус документов изменился."
        )

    test_queries = [
        query
        for query in benchmark["queries"]
        if query["split"] == "test"
    ]

    selected_groups = {}

    for query in test_queries:
        selected_groups.setdefault(
            query["family"],
            query["group_id"]
        )

    selected = [
        query
        for query in test_queries
        if query["group_id"] == selected_groups[
            query["family"]
        ]
    ]

    if len(selected) != 8:
        raise ValueError(
            "Ожидалось восемь тестовых запросов."
        )

    cases = []

    for query in selected:
        cases.append({
            "case_id": query["query_id"],
            "query": query["query"],
            "language": query["language"],
            "family": query["family"],
            "relevant_ids": query["relevant_ids"],
            "filters": SearchFilters(),
            "expect_empty": False
        })

    cases.extend([
        {
            "case_id": "empty_en",
            "query": "Find a luxury apartment",
            "language": "en",
            "family": "impossible_budget",
            "relevant_ids": [],
            "filters": SearchFilters(
                max_price=0
            ),
            "expect_empty": True
        },
        {
            "case_id": "empty_ru",
            "query": "Найди роскошную квартиру",
            "language": "ru",
            "family": "impossible_budget",
            "relevant_ids": [],
            "filters": SearchFilters(
                max_price=0
            ),
            "expect_empty": True
        }
    ])

    return cases


def ratio(numerator, denominator):
    if denominator == 0:
        return None

    return numerator / denominator


def evaluate_case(case, result):
    relevant = set(
        case["relevant_ids"]
    )

    context = set(
        result["context_ids"]
    )

    recommendations = result[
        "recommendations"
    ]

    recommended_ids = [
        item["id"]
        for item in recommendations
    ]

    filters_data = result["filters"].copy()

    for field in ["amenities", "pets"]:
        filters_data[field] = tuple(
            filters_data[field]
        )

    filters = SearchFilters(
        **filters_data
    )

    citation_hits = sum(
        document_id in context
        for document_id in recommended_ids
    )

    relevant_hits = sum(
        document_id in relevant
        for document_id in recommended_ids
    )

    compliant = sum(
        matches_filters(
            item,
            filters
        )
        for item in recommendations
    )

    expected_empty = case["expect_empty"]

    empty_correct = (
        not recommendations
        and not result["llm_called"]
        and result["status"] == "no_candidates"
    )

    return {
        "case_id": case["case_id"],
        "query": case["query"],
        "language": case["language"],
        "family": case["family"],
        "expected_empty": expected_empty,
        "status": result["status"],
        "execution_success": True,
        "relevant_count": len(relevant),
        "context_count": len(context),
        "recommendations_count": len(
            recommendations
        ),
        "answer_returned": bool(
            recommendations
        ),
        "context_hit": (
            float(bool(context & relevant))
            if not expected_empty
            else None
        ),
        "context_recall": ratio(
            len(context & relevant),
            len(relevant)
        ),
        "answer_precision": ratio(
            relevant_hits,
            len(recommendations)
        ),
        "answer_hit": (
            float(relevant_hits > 0)
            if not expected_empty
            else None
        ),
        "citation_validity": ratio(
            citation_hits,
            len(recommendations)
        ),
        "filter_compliance": ratio(
            compliant,
            len(recommendations)
        ),
        "generation_valid": result[
            "generation_valid"
        ],
        "validation_errors_count": len(
            result["validation_errors"]
        ),
        "empty_correct": (
            float(empty_correct)
            if expected_empty
            else None
        ),
        "llm_called": result["llm_called"],
        "retrieval_ms": result["retrieval_ms"],
        "generation_ms": result["generation_ms"],
        "total_ms": result["total_ms"],
        "error": None
    }


def mean_or_none(series):
    values = series.dropna()

    if values.empty:
        return None

    return float(values.mean())


def summarize(df, pipeline):
    positive = df.loc[
        ~df["expected_empty"]
    ]

    negative = df.loc[
        df["expected_empty"]
    ]

    generated = positive.loc[
        positive["llm_called"].eq(True)
    ]

    completed = df.loc[
        df["execution_success"]
    ]

    answered = positive.loc[
        positive["answer_returned"]
    ]

    return {
        "model": pipeline.llm.model,
        "retrieval_method": (
            "Hybrid + Reranking"
        ),
        "cases_count": len(df),
        "positive_cases": len(positive),
        "negative_cases": len(negative),
        "execution_success_rate": float(
            df["execution_success"].mean()
        ),
        "context_hit_rate": mean_or_none(
            positive["context_hit"]
        ),
        "mean_context_recall": mean_or_none(
            positive["context_recall"]
        ),
        "answer_rate": float(
            positive["answer_returned"].mean()
        ),
        "answer_hit_rate": mean_or_none(
            positive["answer_hit"]
        ),
        "answered_cases": len(answered),
        "mean_answer_precision_on_answered": (
            mean_or_none(
                answered["answer_precision"]
            )
        ),
        "citation_validity_on_answered": (
            mean_or_none(
                answered["citation_validity"]
            )
        ),
        "filter_compliance_on_answered": (
            mean_or_none(
                answered["filter_compliance"]
            )
        ),
        "generation_validity_on_completed_calls": (
            mean_or_none(
                generated["generation_valid"]
            )
        ),
        "no_result_accuracy": mean_or_none(
            negative["empty_correct"]
        ),
        "mean_retrieval_ms": mean_or_none(
            completed["retrieval_ms"]
        ),
        "mean_generation_ms": mean_or_none(
            generated["generation_ms"]
        ),
        "mean_total_ms": mean_or_none(
            completed["total_ms"]
        ),
        "benchmark_sha256": calculate_sha256(
            BENCHMARK_PATH
        )
    }


def save_json(path, data):
    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )


def evaluate_rag():
    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    cases = load_cases()

    pipeline = RAGPipeline.load(
        device="cpu",
        rerank=True
    )

    pipeline.search_engine.get_reranker()

    rows = []

    examples = []

    for index, case in enumerate(
        cases,
        start=1
    ):
        print(
            f"\n[{index}/{len(cases)}] "
            f"{case['query']}",
            flush=True
        )

        try:
            result = pipeline.answer(
                query=case["query"],
                filters=case["filters"],
                language=case["language"]
            )

            row = evaluate_case(
                case,
                result
            )

            examples.append({
                "case_id": case["case_id"],
                "result": result
            })

            print(result["answer"])

            print(
                f"Время: "
                f"{result['total_ms']:.2f} мс"
            )

        except (
            RuntimeError,
            ValueError
        ) as error:
            row = {
                "case_id": case["case_id"],
                "query": case["query"],
                "language": case["language"],
                "family": case["family"],
                "expected_empty": case["expect_empty"],
                "status": "error",
                "execution_success": False,
                "answer_returned": False,
                "answer_hit": (
                    None
                    if case["expect_empty"]
                    else 0.0
                ),
                "empty_correct": (
                    0.0
                    if case["expect_empty"]
                    else None
                ),
                "llm_called": None,
                "error": str(error)
            }

            examples.append({
                "case_id": case["case_id"],
                "error": str(error)
            })

            print(f"Ошибка: {error}")

        rows.append(row)

    df = pd.DataFrame(rows)

    required_columns = [
        "context_hit",
        "context_recall",
        "answer_precision",
        "citation_validity",
        "filter_compliance",
        "generation_valid",
        "retrieval_ms",
        "generation_ms",
        "total_ms"
    ]

    for column in required_columns:
        if column not in df:
            df[column] = None

    summary = summarize(
        df,
        pipeline
    )

    df.to_csv(
        REPORT_PATH / "rag_results.csv",
        index=False
    )

    save_json(
        REPORT_PATH / "rag_examples.json",
        examples
    )

    save_json(
        REPORT_PATH / "rag_summary.json",
        summary
    )

    print("\nРезультаты оценки RAG:")

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4
        )
    )

    print(
        "\nОценка RAG завершена."
    )

    return summary


if __name__ == "__main__":
    evaluate_rag()
