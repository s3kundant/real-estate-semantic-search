
import argparse
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from config import (
    DOCUMENTS_PATH,
    INDEXES_DIR,
    REPORTS_DIR,
    TOP_K,
    create_directories
)
from build_documents import (
    load_documents,
    calculate_sha256
)


INDEX_PATH = INDEXES_DIR / "tfidf_index.joblib"

MAX_FEATURES = 60000


class TfidfSearch:

    def __init__(self, documents, vectorizer, matrix):
        self.documents = documents
        self.vectorizer = vectorizer
        self.matrix = matrix

        if len(documents) != matrix.shape[0]:
            raise ValueError(
                "Количество документов не соответствует "
                "размерности индекса."
            )

        if len(vectorizer.vocabulary_) != matrix.shape[1]:
            raise ValueError(
                "Размер словаря не соответствует "
                "размерности индекса."
            )

    @classmethod
    def load(cls):
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                "Индекс не найден. Запустите "
                "python src/tfidf_search.py --build"
            )

        documents = load_documents()

        artifact = joblib.load(INDEX_PATH)

        current_hash = calculate_sha256(
            DOCUMENTS_PATH
        )

        if artifact["documents_sha256"] != current_hash:
            raise ValueError(
                "Корпус документов изменился. "
                "Перестройте поисковый индекс."
            )

        document_ids = [
            document["id"]
            for document in documents
        ]

        if artifact["document_ids"] != document_ids:
            raise ValueError(
                "Порядок документов не соответствует индексу."
            )

        return cls(
            documents=documents,
            vectorizer=artifact["vectorizer"],
            matrix=artifact["matrix"]
        )

    def get_scores(self, query):
        query = query.strip()

        if not query:
            raise ValueError(
                "Поисковый запрос не может быть пустым."
            )

        query_vector = self.vectorizer.transform(
            [query]
        )

        scores = (
            self.matrix
            @ query_vector.T
        ).toarray().ravel()

        return np.clip(
            scores,
            0.0,
            1.0
        )

    def search(self, query, top_k=TOP_K):
        if top_k <= 0:
            raise ValueError(
                "Количество результатов должно быть положительным."
            )

        scores = self.get_scores(query)

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            if score <= 0:
                break

            document = self.documents[index]

            results.append({
                "rank": len(results) + 1,
                "id": document["id"],
                "score": score,
                "text": document["text"],
                "metadata": document["metadata"]
            })

            if len(results) >= top_k:
                break

        return results


def build_index():
    create_directories()

    documents = load_documents()

    texts = [
        document["text"]
        for document in documents
    ]

    document_ids = [
        document["id"]
        for document in documents
    ]

    print("Начато построение индекса TF-IDF.")
    print(f"Количество документов: {len(documents)}")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=MAX_FEATURES,
        min_df=1,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b"
    )

    start_time = perf_counter()

    matrix = vectorizer.fit_transform(
        texts
    ).tocsr()

    build_time = perf_counter() - start_time

    assert matrix.shape[0] == len(documents)
    assert matrix.shape[1] > 0
    assert np.isfinite(matrix.data).all()

    documents_hash = calculate_sha256(
        DOCUMENTS_PATH
    )

    artifact = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "document_ids": document_ids,
        "documents_sha256": documents_hash
    }

    temporary_path = INDEX_PATH.with_suffix(
        ".joblib.tmp"
    )

    joblib.dump(
        artifact,
        temporary_path,
        compress=3
    )

    temporary_path.replace(INDEX_PATH)

    search_engine = TfidfSearch.load()

    test_scores = search_engine.get_scores(
        documents[0]["text"]
    )

    assert np.isclose(
        test_scores[0],
        1.0,
        atol=1e-5
    )

    total_elements = (
        matrix.shape[0] * matrix.shape[1]
    )

    density = matrix.nnz / total_elements

    matrix_size_bytes = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    summary = {
        "algorithm": "TF-IDF",
        "similarity": "cosine",
        "documents_count": len(documents),
        "vocabulary_size": len(
            vectorizer.vocabulary_
        ),
        "matrix_shape": list(matrix.shape),
        "nonzero_elements": int(matrix.nnz),
        "density_percent": float(
            density * 100
        ),
        "sparsity_percent": float(
            (1 - density) * 100
        ),
        "matrix_dtype": str(matrix.dtype),
        "matrix_size_bytes": int(
            matrix_size_bytes
        ),
        "index_size_bytes": INDEX_PATH.stat().st_size,
        "build_time_seconds": build_time,
        "documents_sha256": documents_hash,
        "parameters": {
            "ngram_range": [1, 2],
            "max_features": MAX_FEATURES,
            "min_df": 1,
            "sublinear_tf": True,
            "norm": "l2",
            "lowercase": True
        }
    }

    reports_path = REPORTS_DIR / "search"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        reports_path / "tfidf_index_info.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    print("\nХарактеристики индекса:")

    print(
        f"Размер словаря: "
        f"{summary['vocabulary_size']}"
    )

    print(f"Размерность матрицы: {matrix.shape}")

    print(
        f"Ненулевые элементы: "
        f"{matrix.nnz}"
    )

    print(
        f"Разреженность: "
        f"{summary['sparsity_percent']:.4f}%"
    )

    print(
        f"Размер матрицы: "
        f"{matrix_size_bytes / 1024 / 1024:.2f} МБ"
    )

    print(
        f"Размер файла индекса: "
        f"{summary['index_size_bytes'] / 1024 / 1024:.2f} МБ"
    )

    print(
        f"Время построения: "
        f"{build_time:.4f} сек."
    )

    print(f"\nИндекс сохранён: {INDEX_PATH}")

    print("Проверка сохранённого индекса пройдена.")
    print("Построение индекса успешно завершено.")

    return search_engine


def print_results(results):
    if not results:
        print(
            "Объявления с лексическими совпадениями "
            "не найдены."
        )

        return

    for result in results:
        metadata = result["metadata"]

        title = metadata["title"] or "Без заголовка"

        location = ", ".join(
            value
            for value in [
                metadata["city"],
                metadata["state"]
            ]
            if value
        ) or "Не указано"

        bedrooms = metadata["bedrooms"]

        bedrooms_display = (
            bedrooms
            if bedrooms is not None
            else "Не указано"
        )

        amenities = ", ".join(
            metadata["amenities"]
        ) or "Не указаны"

        pets = ", ".join(
            metadata["pets_allowed"]
        ) or "Не указано"

        description = metadata["body"] or ""

        if len(description) > 250:
            description = description[:250] + "..."

        print("\n" + "=" * 70)

        print(f"{result['rank']}. {title}")

        print(f"ID: {result['id']}")

        print(
            f"Сходство: "
            f"{result['score']:.4f}"
        )

        print(f"Местоположение: {location}")

        print(
            f"Стоимость: "
            f"${metadata['price']:,.2f}/месяц"
        )

        print(f"Спален: {bedrooms_display}")
        print(f"Удобства: {amenities}")
        print(f"Животные: {pets}")
        print(f"Описание: {description}")


def run_search(search_engine, query, top_k):
    start_time = perf_counter()

    results = search_engine.search(
        query,
        top_k=top_k
    )

    elapsed_time = perf_counter() - start_time

    print(f"\nПоисковый запрос: {query}")
    print(f"Найдено результатов: {len(results)}")

    print(
        f"Время поиска: "
        f"{elapsed_time * 1000:.2f} мс"
    )

    print_results(results)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Поиск объявлений с помощью TF-IDF"
    )

    parser.add_argument(
        "--build",
        action="store_true",
        help="Построить поисковый индекс"
    )

    parser.add_argument(
        "--query",
        type=str,
        help="Поисковый запрос"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Количество результатов"
    )

    args = parser.parse_args()

    if not args.build and args.query is None:
        parser.error(
            "Укажите --build или --query"
        )

    if args.top_k <= 0:
        parser.error(
            "--top-k должен быть положительным"
        )

    if args.query is not None and not args.query.strip():
        parser.error(
            "Поисковый запрос не может быть пустым"
        )

    search_engine = None

    if args.build:
        search_engine = build_index()

    if args.query is not None:
        if search_engine is None:
            search_engine = TfidfSearch.load()

        run_search(
            search_engine,
            args.query,
            args.top_k
        )


if __name__ == "__main__":
    main()
