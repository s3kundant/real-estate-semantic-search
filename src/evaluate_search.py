
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json

from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import DOCUMENTS_PATH, REPORTS_DIR
from build_documents import calculate_sha256
from build_benchmark import BENCHMARK_PATH
from tfidf_search import TfidfSearch
from hybrid_search import HybridSearch
from search_metrics import calculate_metrics


TOP_K = 10

CANDIDATE_K = 20

RERANK_K = 20

PRIMARY_METRIC = "ndcg_at_10"

MODEL_NAMES = [
    "TF-IDF",
    "BM25",
    "Semantic Search",
    "Hybrid Search",
    "Hybrid + Reranking"
]

EVALUATION_REPORTS_PATH = (
    REPORTS_DIR / "evaluation"
)


def load_benchmark(documents):
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            "Запустите python src/build_benchmark.py"
        )

    with open(
        BENCHMARK_PATH,
        encoding="utf-8"
    ) as file:
        benchmark = json.load(file)

    current_hash = calculate_sha256(
        DOCUMENTS_PATH
    )

    if benchmark["documents_sha256"] != current_hash:
        raise ValueError(
            "Корпус документов изменился. "
            "Пересоздайте тестовый набор."
        )

    valid_ids = {
        document["id"]
        for document in documents
    }

    query_ids = set()
    groups = {}

    for query in benchmark["queries"]:
        query_id = query["query_id"]

        if query_id in query_ids:
            raise ValueError(
                f"Повторяющийся запрос: {query_id}"
            )

        query_ids.add(query_id)

        relevant = set(
            query["relevant_ids"]
        )

        if not relevant:
            raise ValueError(
                f"Нет релевантных документов: {query_id}"
            )

        if not relevant.issubset(valid_ids):
            raise ValueError(
                f"Неизвестные документы: {query_id}"
            )

        group_id = query["group_id"]

        groups.setdefault(
            group_id,
            []
        ).append(query)

    for group_id, queries in groups.items():
        if len(queries) != 2:
            raise ValueError(
                f"Некорректная группа: {group_id}"
            )

        languages = {
            query["language"]
            for query in queries
        }

        splits = {
            query["split"]
            for query in queries
        }

        if languages != {"en", "ru"}:
            raise ValueError(
                f"Некорректные языки: {group_id}"
            )

        if len(splits) != 1:
            raise ValueError(
                f"Пересечение выборок: {group_id}"
            )

        if set(queries[0]["relevant_ids"]) != set(
            queries[1]["relevant_ids"]
        ):
            raise ValueError(
                f"Различается разметка: {group_id}"
            )

    return benchmark


def timed_call(function):
    start_time = perf_counter()

    result = function()

    elapsed_ms = (
        perf_counter() - start_time
    ) * 1000

    return result, elapsed_ms


def run_algorithms(
    query,
    tfidf,
    hybrid
):
    results = {}

    results["TF-IDF"] = timed_call(
        lambda: tfidf.search(
            query,
            top_k=TOP_K
        )
    )

    results["BM25"] = timed_call(
        lambda: hybrid.bm25.search(
            query,
            top_k=TOP_K
        )
    )

    results["Semantic Search"] = timed_call(
        lambda: hybrid.semantic.search(
            query,
            top_k=TOP_K
        )
    )

    hybrid_candidates, hybrid_latency = timed_call(
        lambda: hybrid.search(
            query=query,
            top_k=RERANK_K,
            candidate_k=CANDIDATE_K,
            rerank=False,
            auto_filters=False
        )
    )

    results["Hybrid Search"] = (
        hybrid_candidates[:TOP_K],
        hybrid_latency
    )

    reranked, rerank_latency = timed_call(
        lambda: hybrid.get_reranker().rerank(
            query,
            hybrid_candidates,
            TOP_K
        )
    )

    results["Hybrid + Reranking"] = (
        reranked,
        hybrid_latency + rerank_latency
    )

    return results


def evaluate_queries(
    queries,
    tfidf,
    hybrid
):
    rows = []

    for index, query_data in enumerate(
        queries,
        start=1
    ):
        query = query_data["query"]

        print(
            f"[{index}/{len(queries)}] "
            f"{query_data['query_id']}: {query}",
            flush=True
        )

        results = run_algorithms(
            query,
            tfidf,
            hybrid
        )

        for model_name in MODEL_NAMES:
            documents, latency = results[
                model_name
            ]

            retrieved_ids = [
                document["id"]
                for document in documents
            ]

            metrics = calculate_metrics(
                retrieved_ids,
                query_data["relevant_ids"]
            )

            rows.append({
                "query_id": query_data["query_id"],
                "group_id": query_data["group_id"],
                "split": query_data["split"],
                "language": query_data["language"],
                "family": query_data["family"],
                "query": query,
                "model": model_name,
                "relevant_count": len(
                    query_data["relevant_ids"]
                ),
                "retrieved_count": len(
                    retrieved_ids
                ),
                "retrieved_ids": json.dumps(
                    retrieved_ids
                ),
                "latency_ms": latency,
                **metrics
            })

    return pd.DataFrame(rows)


def summarize_results(df, group_columns):
    metric_columns = [
        column
        for column in df.columns
        if "_at_" in column
    ]

    rows = []

    for group_keys, group in df.groupby(
        group_columns,
        sort=False
    ):
        if not isinstance(
            group_keys,
            tuple
        ):
            group_keys = (group_keys,)

        row = dict(
            zip(
                group_columns,
                group_keys
            )
        )

        row["queries_count"] = len(group)

        for column in metric_columns:
            row[column] = float(
                group[column].mean()
            )

        row["mean_latency_ms"] = float(
            group["latency_ms"].mean()
        )

        row["median_latency_ms"] = float(
            group["latency_ms"].median()
        )

        row["p95_latency_ms"] = float(
            group["latency_ms"].quantile(0.95)
        )

        rows.append(row)

    summary = pd.DataFrame(rows)

    return summary.sort_values(
        [PRIMARY_METRIC, "model"],
        ascending=[False, True]
    ).reset_index(drop=True)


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


def save_plot(fig, filename):
    fig.tight_layout()

    fig.savefig(
        EVALUATION_REPORTS_PATH / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_metric_plot(
    summary,
    metric,
    title,
    filename
):
    ordered = summary.sort_values(
        metric,
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        ordered["model"],
        ordered[metric]
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    ax.set_xlim(0, 1.12)
    ax.set_title(title)
    ax.set_xlabel(metric)

    save_plot(
        fig,
        filename
    )


def create_plots(
    test_summary,
    language_summary
):
    sns.set_theme(
        style="whitegrid"
    )

    plots = [
        (
            "ndcg_at_10",
            "Сравнение качества ранжирования",
            "ndcg_comparison.png"
        ),
        (
            "precision_at_10",
            "Сравнение точности поиска",
            "precision_comparison.png"
        ),
        (
            "recall_at_10",
            "Сравнение полноты поиска",
            "recall_comparison.png"
        ),
        (
            "mrr_at_10",
            "Позиция первого релевантного результата",
            "mrr_comparison.png"
        ),
        (
            "hit_rate_at_10",
            "Доля запросов с релевантным результатом",
            "hit_rate_comparison.png"
        )
    ]

    for metric, title, filename in plots:
        create_metric_plot(
            test_summary,
            metric,
            title,
            filename
        )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    latency = test_summary.sort_values(
        "mean_latency_ms",
        ascending=True
    )

    ax.barh(
        latency["model"],
        latency["mean_latency_ms"],
        label="Среднее время"
    )

    ax.scatter(
        latency["p95_latency_ms"],
        latency["model"],
        marker="D",
        label="P95"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Время запроса, мс")
    ax.set_title("Скорость поисковых алгоритмов")
    ax.legend()

    save_plot(
        fig,
        "latency_comparison.png"
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    language_pivot = (
        language_summary.pivot(
            index="model",
            columns="language",
            values=PRIMARY_METRIC
        ).reindex(MODEL_NAMES)
    )

    language_pivot = language_pivot.rename(
        columns={
            "en": "Английский",
            "ru": "Русский"
        }
    )

    language_pivot.plot(
        kind="bar",
        ax=ax,
        rot=15
    )

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Качество поиска на разных языках"
    )

    ax.set_xlabel("")
    ax.set_ylabel("NDCG@10")

    save_plot(
        fig,
        "language_comparison.png"
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for _, row in test_summary.iterrows():
        ax.scatter(
            row["mean_latency_ms"],
            row[PRIMARY_METRIC],
            s=90
        )

        ax.annotate(
            row["model"],
            (
                row["mean_latency_ms"],
                row[PRIMARY_METRIC]
            ),
            xytext=(5, 7),
            textcoords="offset points"
        )

    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)

    ax.set_xlabel(
        "Среднее время запроса, мс"
    )

    ax.set_ylabel("NDCG@10")

    ax.set_title(
        "Соотношение качества и скорости поиска"
    )

    save_plot(
        fig,
        "quality_latency_tradeoff.png"
    )


def evaluate_search(device="cpu"):
    EVALUATION_REPORTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Загрузка TF-IDF...", flush=True)

    tfidf = TfidfSearch.load()

    print(
        "Загрузка гибридной системы...",
        flush=True
    )

    hybrid = HybridSearch.load(
        device=device,
        reranker_device="cpu"
    )

    if [
        document["id"]
        for document in tfidf.documents
    ] != [
        document["id"]
        for document in hybrid.documents
    ]:
        raise ValueError(
            "Поисковые корпуса не совпадают."
        )

    benchmark = load_benchmark(
        hybrid.documents
    )

    dev_queries = [
        query
        for query in benchmark["queries"]
        if query["split"] == "dev"
    ]

    test_queries = [
        query
        for query in benchmark["queries"]
        if query["split"] == "test"
    ]

    print("\nЗагрузка Cross-Encoder...")

    hybrid.get_reranker()

    print("\nПрогрев поисковых алгоритмов...")

    run_algorithms(
        dev_queries[0]["query"],
        tfidf,
        hybrid
    )

    print(
        "\nОценка на Development-выборке...",
        flush=True
    )

    dev_results = evaluate_queries(
        dev_queries,
        tfidf,
        hybrid
    )

    dev_summary = summarize_results(
        dev_results,
        ["model"]
    )

    selected_model = (
        dev_summary.iloc[0]["model"]
    )

    selection = {
        "model": selected_model,
        "selection_split": "dev",
        "primary_metric": PRIMARY_METRIC,
        "dev_ndcg_at_10": float(
            dev_summary.iloc[0][PRIMARY_METRIC]
        ),
        "candidate_k": CANDIDATE_K,
        "rerank_k": RERANK_K,
        "top_k": TOP_K,
        "benchmark_sha256": calculate_sha256(
            BENCHMARK_PATH
        )
    }

    save_json(
        EVALUATION_REPORTS_PATH
        / "selected_model.json",
        selection
    )

    dev_summary.to_csv(
        EVALUATION_REPORTS_PATH
        / "dev_summary.csv",
        index=False
    )

    print(
        f"\nМодель выбрана по Development: "
        f"{selected_model}"
    )

    print(
        "\nОценка на Test-выборке...",
        flush=True
    )

    test_results = evaluate_queries(
        test_queries,
        tfidf,
        hybrid
    )

    test_summary = summarize_results(
        test_results,
        ["model"]
    )

    language_summary = summarize_results(
        test_results,
        ["language", "model"]
    )

    family_summary = summarize_results(
        test_results,
        ["family", "model"]
    )

    all_results = pd.concat(
        [
            dev_results,
            test_results
        ],
        ignore_index=True
    )

    assert len(all_results) == (
        benchmark["queries_count"]
        * len(MODEL_NAMES)
    )

    metric_columns = [
        column
        for column in all_results.columns
        if "_at_" in column
    ]

    values = all_results[
        metric_columns
    ].to_numpy()

    assert np.isfinite(values).all()

    assert np.all(
        (values >= 0)
        & (values <= 1 + 1e-10)
    )

    all_results.to_csv(
        EVALUATION_REPORTS_PATH
        / "query_results.csv",
        index=False
    )

    test_summary.to_csv(
        EVALUATION_REPORTS_PATH
        / "test_summary.csv",
        index=False
    )

    language_summary.to_csv(
        EVALUATION_REPORTS_PATH
        / "language_summary.csv",
        index=False
    )

    family_summary.to_csv(
        EVALUATION_REPORTS_PATH
        / "family_summary.csv",
        index=False
    )

    selected_test = test_summary.loc[
        test_summary["model"].eq(selected_model)
    ].iloc[0].to_dict()

    baseline = test_summary.loc[
        test_summary["model"].eq("TF-IDF")
    ].iloc[0]

    baseline_ndcg = float(
        baseline[PRIMARY_METRIC]
    )

    selected_ndcg = float(
        selected_test[PRIMARY_METRIC]
    )

    improvement = (
        (
            selected_ndcg - baseline_ndcg
        )
        / baseline_ndcg
        * 100
        if baseline_ndcg > 0
        else None
    )

    final_summary = {
        "documents_count": (
            benchmark["documents_count"]
        ),
        "scenarios_count": (
            benchmark["scenarios_count"]
        ),
        "queries_count": (
            benchmark["queries_count"]
        ),
        "dev_queries": len(dev_queries),
        "test_queries": len(test_queries),
        "models_count": len(MODEL_NAMES),
        "evaluations_count": len(all_results),
        "primary_metric": PRIMARY_METRIC,
        "labeling_method": (
            benchmark["labeling_method"]
        ),
        "device": hybrid.semantic.encoder.device,
        "reranker_device": "cpu",
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "rerank_k": RERANK_K,
        "filters_enabled": False,
        "selected_model": selected_model,
        "selected_model_test_metrics": selected_test,
        "baseline_test_ndcg_at_10": baseline_ndcg,
        "ndcg_absolute_improvement": (
            selected_ndcg - baseline_ndcg
        ),
        "ndcg_relative_improvement_percent": (
            improvement
        ),
        "benchmark_sha256": calculate_sha256(
            BENCHMARK_PATH
        )
    }

    save_json(
        EVALUATION_REPORTS_PATH
        / "evaluation_summary.json",
        final_summary
    )

    create_plots(
        test_summary,
        language_summary
    )

    display_columns = [
        "model",
        "precision_at_10",
        "recall_at_10",
        "hit_rate_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "mean_latency_ms",
        "p95_latency_ms"
    ]

    print("\nDevelopment-выборка:")

    print(
        dev_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nTest-выборка:")

    print(
        test_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nРезультаты по языкам:")

    print(
        language_summary[
            [
                "language",
                "model",
                PRIMARY_METRIC,
                "mean_latency_ms"
            ]
        ].round(4).to_string(index=False)
    )

    print(
        f"\nВыбранная модель: {selected_model}"
    )

    print(
        f"Test NDCG@10: "
        f"{selected_ndcg:.4f}"
    )

    print(
        f"Baseline NDCG@10: "
        f"{baseline_ndcg:.4f}"
    )

    if improvement is not None:
        print(
            f"Относительное изменение NDCG@10: "
            f"{improvement:.2f}%"
        )

    print(
        f"\nОтчёты сохранены: "
        f"{EVALUATION_REPORTS_PATH}"
    )

    print("Оценка качества поиска завершена.")

    return final_summary


def main():
    parser = argparse.ArgumentParser(
        description="Оценка качества поиска"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="cpu"
    )

    args = parser.parse_args()

    evaluate_search(
        device=args.device
    )


if __name__ == "__main__":
    main()
