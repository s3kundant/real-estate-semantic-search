
import argparse
import json
from time import perf_counter

import faiss
import numpy as np

from config import (
    DOCUMENTS_PATH,
    EMBEDDING_MODEL,
    INDEXES_DIR,
    REPORTS_DIR,
    TOP_K,
    create_directories
)
from build_documents import (
    load_documents,
    calculate_sha256
)
from embedding_model import (
    EmbeddingModel,
    EMBEDDING_DIMENSION,
    MAX_SEQUENCE_LENGTH,
    DEFAULT_BATCH_SIZE
)


EMBEDDINGS_PATH = INDEXES_DIR / "embeddings.npy"

INDEX_PATH = INDEXES_DIR / "faiss_index.bin"

METADATA_PATH = (
    INDEXES_DIR / "semantic_metadata.json"
)


class SemanticSearch:

    def __init__(self, documents, encoder, index):
        self.documents = documents
        self.encoder = encoder
        self.index = index

        if index.ntotal != len(documents):
            raise ValueError(
                "Количество векторов не соответствует "
                "количеству документов."
            )

        if index.d != encoder.dimension:
            raise ValueError(
                "Размерность индекса не соответствует модели."
            )

        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError(
                "Некорректная метрика индекса."
            )

    @classmethod
    def load(
        cls,
        device="auto",
        batch_size=DEFAULT_BATCH_SIZE
    ):
        for path in [
            INDEX_PATH,
            METADATA_PATH
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    "Семантический индекс не найден. "
                    "Запустите python src/semantic_search.py --build"
                )

        documents = load_documents()

        with open(
            METADATA_PATH,
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        current_hash = calculate_sha256(
            DOCUMENTS_PATH
        )

        if metadata["documents_sha256"] != current_hash:
            raise ValueError(
                "Корпус документов изменился. "
                "Перестройте семантический индекс."
            )

        if metadata["model"] != EMBEDDING_MODEL:
            raise ValueError(
                "Модель эмбеддингов изменилась."
            )

        if metadata["max_sequence_length"] != MAX_SEQUENCE_LENGTH:
            raise ValueError(
                "Изменилась конфигурация эмбеддингов."
            )

        if metadata["index_sha256"] != calculate_sha256(INDEX_PATH):
            raise ValueError(
                "Контрольная сумма индекса не совпадает."
            )

        document_ids = [
            document["id"]
            for document in documents
        ]

        if metadata["document_ids"] != document_ids:
            raise ValueError(
                "Порядок документов не соответствует индексу."
            )

        index = faiss.read_index(
            str(INDEX_PATH)
        )

        encoder = EmbeddingModel(
            device=device,
            batch_size=batch_size,
            local=True
        )

        return cls(
            documents=documents,
            encoder=encoder,
            index=index
        )

    def get_scores(self, query):
        query = query.strip()

        if not query:
            raise ValueError(
                "Поисковый запрос не может быть пустым."
            )

        query_embedding = (
            self.encoder.encode_query(query)
        )

        distances, indices = self.index.search(
            query_embedding,
            len(self.documents)
        )

        positions = indices[0]

        if (
            np.any(positions < 0)
            or len(np.unique(positions)) != len(self.documents)
        ):
            raise ValueError(
                "Индекс вернул некорректные позиции."
            )

        scores = np.empty(
            len(self.documents),
            dtype=np.float32
        )

        scores[positions] = distances[0]

        return np.clip(
            scores,
            -1.0,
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
        )[:top_k]

        results = []

        for index in ranked_indices:
            document = self.documents[index]

            results.append({
                "rank": len(results) + 1,
                "id": document["id"],
                "score": float(scores[index]),
                "text": document["text"],
                "metadata": document["metadata"]
            })

        return results


def save_json(path, data):
    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary_path,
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

    temporary_path.replace(path)


def build_index(
    device="auto",
    batch_size=DEFAULT_BATCH_SIZE
):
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

    documents_hash = calculate_sha256(
        DOCUMENTS_PATH
    )

    print("Начата подготовка семантического индекса.")
    print(f"Количество документов: {len(documents)}")

    encoder = EmbeddingModel(
        device=device,
        batch_size=batch_size
    )

    print(
        "\nГенерация эмбеддингов...",
        flush=True
    )

    start_time = perf_counter()

    embeddings = encoder.encode_documents(
        texts
    )

    embedding_time = (
        perf_counter() - start_time
    )

    assert embeddings.shape == (
        len(documents),
        EMBEDDING_DIMENSION
    )

    print(
        f"\nРазмерность матрицы: {embeddings.shape}"
    )

    print(
        f"Время генерации: "
        f"{embedding_time:.2f} сек."
    )

    print("\nПостроение индекса FAISS...")

    index_start = perf_counter()

    index = faiss.IndexFlatIP(
        EMBEDDING_DIMENSION
    )

    index.add(embeddings)

    index_time = perf_counter() - index_start

    assert index.ntotal == len(documents)
    assert index.d == EMBEDDING_DIMENSION

    distances, positions = index.search(
        embeddings[:1],
        1
    )

    assert positions[0][0] >= 0

    np.testing.assert_allclose(
        distances[0][0],
        1.0,
        atol=1e-4
    )

    METADATA_PATH.unlink(
        missing_ok=True
    )

    print("\nСохранение модели и индекса...")

    encoder.save()

    np.save(
        EMBEDDINGS_PATH,
        embeddings,
        allow_pickle=False
    )

    temporary_index_path = INDEX_PATH.with_suffix(
        ".bin.tmp"
    )

    faiss.write_index(
        index,
        str(temporary_index_path)
    )

    temporary_index_path.replace(
        INDEX_PATH
    )

    restored_index = faiss.read_index(
        str(INDEX_PATH)
    )

    restored_distances, _ = restored_index.search(
        embeddings[:1],
        1
    )

    np.testing.assert_allclose(
        distances,
        restored_distances,
        atol=1e-6
    )

    assert restored_index.ntotal == len(documents)

    restored_embeddings = np.load(
        EMBEDDINGS_PATH,
        mmap_mode="r",
        allow_pickle=False
    )

    assert restored_embeddings.shape == embeddings.shape

    np.testing.assert_allclose(
        restored_embeddings[:5],
        embeddings[:5]
    )

    metadata = {
        "model": EMBEDDING_MODEL,
        "dimension": EMBEDDING_DIMENSION,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "documents_count": len(documents),
        "document_ids": document_ids,
        "documents_sha256": documents_hash,
        "index_sha256": calculate_sha256(INDEX_PATH),
        "embeddings_sha256": calculate_sha256(
            EMBEDDINGS_PATH
        ),
        "normalized": True,
        "index_type": "IndexFlatIP"
    }

    save_json(
        METADATA_PATH,
        metadata
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    summary = {
        "algorithm": "Semantic Search",
        "model": EMBEDDING_MODEL,
        "device": encoder.device,
        "batch_size": batch_size,
        "documents_count": len(documents),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "normalized": True,
        "mean_vector_norm": float(norms.mean()),
        "min_vector_norm": float(norms.min()),
        "max_vector_norm": float(norms.max()),
        "index_type": "IndexFlatIP",
        "similarity": "cosine",
        "embedding_time_seconds": embedding_time,
        "index_build_time_seconds": index_time,
        "embeddings_per_second": (
            len(documents) / embedding_time
        ),
        "embeddings_size_bytes": (
            EMBEDDINGS_PATH.stat().st_size
        ),
        "index_size_bytes": (
            INDEX_PATH.stat().st_size
        ),
        "documents_sha256": documents_hash,
        "index_sha256": metadata["index_sha256"],
        "embeddings_sha256": metadata["embeddings_sha256"]
    }

    reports_path = REPORTS_DIR / "search"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    save_json(
        reports_path / "semantic_index_info.json",
        summary
    )

    print("\nХарактеристики семантического индекса:")

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4
        )
    )

    print("\nВсе проверки пройдены.")
    print("Семантический индекс успешно построен.")

    return SemanticSearch(
        documents=documents,
        encoder=encoder,
        index=index
    )


def print_results(results):
    if not results:
        print("Объявления не найдены.")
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
        print(f"Cosine Score: {result['score']:.4f}")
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
        description="Семантический поиск недвижимости"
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

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="auto"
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

    if args.batch_size <= 0:
        parser.error(
            "--batch-size должен быть положительным"
        )

    if args.query is not None and not args.query.strip():
        parser.error(
            "Поисковый запрос не может быть пустым"
        )

    search_engine = None

    if args.build:
        search_engine = build_index(
            device=args.device,
            batch_size=args.batch_size
        )

    if args.query is not None:
        if search_engine is None:
            search_engine = SemanticSearch.load(
                device=args.device,
                batch_size=args.batch_size
            )

        run_search(
            search_engine,
            args.query,
            args.top_k
        )


if __name__ == "__main__":
    main()
