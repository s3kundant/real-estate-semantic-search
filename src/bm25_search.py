
import argparse
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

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


INDEX_PATH = INDEXES_DIR / "bm25_index.joblib"

K1 = 1.2
B = 0.75


class BM25Search:

    def __init__(self, documents, vectorizer, matrix):
        self.documents = documents
        self.vectorizer = vectorizer
        self.matrix = matrix

        if len(documents) != matrix.shape[0]:
            raise ValueError(
                "Количество документов не соответствует индексу."
            )

        if len(vectorizer.vocabulary_) != matrix.shape[1]:
            raise ValueError(
                "Размер словаря не соответствует индексу."
            )

    @classmethod
    def load(cls):
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                "Запустите python src/bm25_search.py --build"
            )

        documents = load_documents()

        artifact = joblib.load(INDEX_PATH)

        current_hash = calculate_sha256(
            DOCUMENTS_PATH
        )

        if artifact["documents_sha256"] != current_hash:
            raise ValueError(
                "Корпус документов изменился. "
                "Перестройте индекс BM25."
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

        query_vector.data.fill(1)

        scores = (
            self.matrix @ query_vector.T
        ).toarray().ravel()

        return scores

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


def create_bm25_matrix(count_matrix, k1=K1, b=B):
    if k1 <= 0:
        raise ValueError("k1 должен быть положительным.")

    if not 0 <= b <= 1:
        raise ValueError("b должен находиться между 0 и 1.")

    matrix = count_matrix.tocsr().copy()

    matrix.sum_duplicates()
    matrix.eliminate_zeros()

    documents_count, vocabulary_size = matrix.shape

    document_lengths = np.asarray(
        matrix.sum(axis=1)
    ).ravel().astype(np.float64)

    average_document_length = float(
        document_lengths.mean()
    )

    if average_document_length <= 0:
        raise ValueError(
            "Средняя длина документа должна быть положительной."
        )

    document_frequency = np.bincount(
        matrix.indices,
        minlength=vocabulary_size
    )

    idf = np.log1p(
        (
            documents_count
            - document_frequency
            + 0.5
        )
        / (document_frequency + 0.5)
    )

    normalization = k1 * (
        1 - b
        + b * document_lengths
        / average_document_length
    )

    repeated_normalization = np.repeat(
        normalization,
        np.diff(matrix.indptr)
    )

    frequencies = matrix.data.astype(
        np.float64
    )

    weights = (
        idf[matrix.indices]
        * frequencies
        * (k1 + 1)
        / (
            frequencies
            + repeated_normalization
        )
    )

    matrix.data = weights.astype(
        np.float32
    )

    statistics = {
        "average_document_length": (
            average_document_length
        ),
        "min_document_length": int(
            document_lengths.min()
        ),
        "max_document_length": int(
            document_lengths.max()
        ),
        "min_idf": float(idf.min()),
        "max_idf": float(idf.max())
    }

    return matrix, statistics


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

    print("Начато построение индекса BM25.")
    print(f"Количество документов: {len(documents)}")

    vectorizer = CountVectorizer(
        lowercase=True,
        ngram_range=(1, 1),
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32
    )

    start_time = perf_counter()

    count_matrix = vectorizer.fit_transform(
        texts
    ).tocsr()

    matrix, statistics = create_bm25_matrix(
        count_matrix
    )

    build_time = perf_counter() - start_time

    assert matrix.shape[0] == len(documents)
    assert matrix.shape[1] > 0
    assert np.isfinite(matrix.data).all()
    assert np.all(matrix.data > 0)

    documents_hash = calculate_sha256(
        DOCUMENTS_PATH
    )

    artifact = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "document_ids": document_ids,
        "documents_sha256": documents_hash,
        "k1": K1,
        "b": B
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

    search_engine = BM25Search.load()

    test_scores = search_engine.get_scores(
        documents[0]["text"]
    )

    assert test_scores[0] > 0
    assert np.isfinite(test_scores).all()

    empty_results = search_engine.search(
        "!!!",
        top_k=5
    )

    assert empty_results == []

    test_results = search_engine.search(
        documents[0]["text"],
        top_k=5
    )

    assert 0 < len(test_results) <= 5

    assert all(
        first["score"] >= second["score"]
        for first, second in zip(
            test_results,
            test_results[1:]
        )
    )

    matrix_size_bytes = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    total_elements = (
        matrix.shape[0]
        * matrix.shape[1]
    )

    density = matrix.nnz / total_elements

    summary = {
        "algorithm": "BM25",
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
        "index_size_bytes": (
            INDEX_PATH.stat().st_size
        ),
        "build_time_seconds": build_time,
        "documents_sha256": documents_hash,
        "parameters": {
            "k1": K1,
            "b": B,
            "ngram_range": [1, 1],
            "lowercase": True,
            "binary_query": True
        },
        **statistics
    }

    reports_path = REPORTS_DIR / "search"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        reports_path / "bm25_index_info.json",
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

    print("\nХарактеристики индекса BM25:")

    print(
        f"Размер словаря: "
        f"{summary['vocabulary_size']}"
    )

    print(f"Размерность матрицы: {matrix.shape}")

    print(
        f"Средняя длина документа: "
        f"{summary['average_document_length']:.2f}"
    )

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
        f"Размер индекса: "
        f"{summary['index_size_bytes'] / 1024 / 1024:.2f} МБ"
    )

    print(
        f"Время построения: "
        f"{build_time:.4f} сек."
    )

    print(f"\nИндекс сохранён: {INDEX_PATH}")

    print("Все проверки пройдены.")
    print("Построение индекса BM25 завершено.")

    return search_engine


def print_results(results):
    if not results:
        print("Подходящие объявления не найдены.")
        return

    for result in results:
        metadata = result["metadata"]

        title = (
            metadata["title"]
            or "Без заголовка"
        )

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
        print(f"BM25 Score: {result['score']:.4f}")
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
        description="Поиск объявлений с помощью BM25"
    )

    parser.add_argument(
        "--build",
        action="store_true"
    )

    parser.add_argument(
        "--query",
        type=str
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K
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
            search_engine = BM25Search.load()

        run_search(
            search_engine,
            args.query,
            args.top_k
        )


if __name__ == "__main__":
    main()
