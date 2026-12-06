
import argparse
import json

from dataclasses import asdict
from time import perf_counter

from bm25_search import BM25Search
from semantic_search import SemanticSearch
from config import TOP_K

from query_filters import (
    SearchFilters,
    resolve_filters,
    get_eligible_indices,
    rank_positions
)

from reranker import SearchReranker


RRF_K = 60

CANDIDATE_K = 50

RERANK_K = 30


def reciprocal_rank_fusion(
    rankings,
    k=RRF_K
):
    if k <= 0:
        raise ValueError(
            "Константа RRF должна быть положительной."
        )

    scores = {}

    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError(
                "Ранжированный список содержит дубликаты."
            )

        for rank, index in enumerate(
            ranking,
            start=1
        ):
            index = int(index)

            scores[index] = (
                scores.get(index, 0.0)
                + 1.0 / (k + rank)
            )

    return scores


class HybridSearch:

    def __init__(
        self,
        bm25,
        semantic,
        reranker_device="cpu"
    ):
        self.bm25 = bm25
        self.semantic = semantic
        self.documents = semantic.documents

        self.reranker_device = reranker_device
        self.reranker = None

        bm25_ids = [
            document["id"]
            for document in bm25.documents
        ]

        semantic_ids = [
            document["id"]
            for document in semantic.documents
        ]

        if bm25_ids != semantic_ids:
            raise ValueError(
                "Корпуса поисковых алгоритмов не совпадают."
            )

    @classmethod
    def load(
        cls,
        device="auto",
        reranker_device="cpu"
    ):
        print("Загрузка индекса BM25...")

        bm25 = BM25Search.load()

        print("Загрузка семантического индекса...")

        semantic = SemanticSearch.load(
            device=device
        )

        return cls(
            bm25=bm25,
            semantic=semantic,
            reranker_device=reranker_device
        )

    def get_reranker(self):
        if self.reranker is None:
            self.reranker = SearchReranker(
                device=self.reranker_device
            )

        return self.reranker

    def search(
        self,
        query,
        top_k=TOP_K,
        filters=None,
        candidate_k=CANDIDATE_K,
        rerank=False,
        rerank_k=RERANK_K,
        auto_filters=True
    ):
        query = query.strip()

        if not query:
            raise ValueError(
                "Поисковый запрос не может быть пустым."
            )

        if min(top_k, candidate_k, rerank_k) <= 0:
            raise ValueError(
                "Количество результатов должно быть положительным."
            )

        filters = resolve_filters(
            query,
            explicit=filters,
            auto_filters=auto_filters
        )

        eligible_indices = get_eligible_indices(
            self.documents,
            filters
        )

        if len(eligible_indices) == 0:
            return []

        retrieval_depth = max(
            top_k,
            candidate_k,
            rerank_k if rerank else 0
        )

        bm25_scores = self.bm25.get_scores(
            query
        )

        semantic_scores = self.semantic.get_scores(
            query
        )

        bm25_indices = rank_positions(
            bm25_scores,
            eligible_indices,
            retrieval_depth,
            positive_only=True
        )

        semantic_indices = rank_positions(
            semantic_scores,
            eligible_indices,
            retrieval_depth
        )

        fused_scores = reciprocal_rank_fusion(
            [
                bm25_indices,
                semantic_indices
            ]
        )

        bm25_ranks = {
            int(index): rank
            for rank, index in enumerate(
                bm25_indices,
                start=1
            )
        }

        semantic_ranks = {
            int(index): rank
            for rank, index in enumerate(
                semantic_indices,
                start=1
            )
        }

        ranked_indices = sorted(
            fused_scores,
            key=lambda index: (
                -fused_scores[index],
                index
            )
        )

        result_limit = (
            max(top_k, rerank_k)
            if rerank
            else top_k
        )

        results = []

        for index in ranked_indices[:result_limit]:
            document = self.documents[index]

            results.append({
                "rank": len(results) + 1,
                "id": document["id"],
                "score": float(fused_scores[index]),
                "rrf_score": float(fused_scores[index]),
                "bm25_score": float(bm25_scores[index]),
                "semantic_score": float(
                    semantic_scores[index]
                ),
                "bm25_rank": bm25_ranks.get(index),
                "semantic_rank": semantic_ranks.get(index),
                "text": document["text"],
                "metadata": document["metadata"]
            })

        if rerank and results:
            results = self.get_reranker().rerank(
                query,
                results,
                top_k
            )

        return results


def print_results(results):
    if not results:
        print(
            "Объявления, соответствующие фильтрам, "
            "не найдены."
        )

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
        print(f"Местоположение: {location}")

        print(
            f"Стоимость: "
            f"${metadata['price']:,.2f}/месяц"
        )

        print(
            f"Спален: "
            f"{metadata['bedrooms']}"
        )

        print(
            f"Ванных комнат: "
            f"{metadata['bathrooms']}"
        )

        print(
            f"Площадь: "
            f"{metadata['square_feet']} ft²"
        )

        print(f"Удобства: {amenities}")
        print(f"Животные: {pets}")

        print(
            f"BM25 Score: "
            f"{result['bm25_score']:.4f}"
        )

        print(
            f"Semantic Score: "
            f"{result['semantic_score']:.4f}"
        )

        print(
            f"RRF Score: "
            f"{result['rrf_score']:.6f}"
        )

        if "rerank_score" in result:
            print(
                f"Rerank Score: "
                f"{result['rerank_score']:.4f}"
            )

            print(
                f"Позиция до reranking: "
                f"{result['hybrid_rank']}"
            )

        print(f"Описание: {description}")


def main():
    parser = argparse.ArgumentParser(
        description="Гибридный поиск недвижимости"
    )

    parser.add_argument(
        "--query",
        required=True
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=CANDIDATE_K
    )

    parser.add_argument(
        "--rerank-k",
        type=int,
        default=RERANK_K
    )

    parser.add_argument(
        "--min-price",
        type=float
    )

    parser.add_argument(
        "--max-price",
        type=float
    )

    parser.add_argument(
        "--bedrooms",
        type=int
    )

    parser.add_argument(
        "--min-bathrooms",
        type=float
    )

    parser.add_argument(
        "--min-area",
        type=float
    )

    parser.add_argument("--city")
    parser.add_argument("--state")

    parser.add_argument(
        "--amenity",
        action="append",
        default=[]
    )

    parser.add_argument(
        "--pet",
        action="append",
        default=[]
    )

    parser.add_argument(
        "--rerank",
        action="store_true"
    )

    parser.add_argument(
        "--no-auto-filters",
        action="store_true"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="auto"
    )

    parser.add_argument(
        "--reranker-device",
        choices=["auto", "cpu", "mps"],
        default="cpu"
    )

    args = parser.parse_args()

    try:
        if not args.query.strip():
            raise ValueError(
                "Поисковый запрос не может быть пустым."
            )

        if min(
            args.top_k,
            args.candidate_k,
            args.rerank_k
        ) <= 0:
            raise ValueError(
                "Количество результатов должно быть положительным."
            )

        explicit_filters = SearchFilters(
            min_price=args.min_price,
            max_price=args.max_price,
            bedrooms=args.bedrooms,
            min_bathrooms=args.min_bathrooms,
            min_area=args.min_area,
            city=args.city,
            state=args.state,
            amenities=tuple(args.amenity),
            pets=tuple(args.pet)
        )

        filters = resolve_filters(
            args.query,
            explicit=explicit_filters,
            auto_filters=not args.no_auto_filters
        )

    except ValueError as error:
        parser.error(str(error))

    print("\nПрименяемые фильтры:")

    print(
        json.dumps(
            asdict(filters),
            ensure_ascii=False,
            indent=4
        )
    )

    engine = HybridSearch.load(
        device=args.device,
        reranker_device=args.reranker_device
    )

    eligible_indices = get_eligible_indices(
        engine.documents,
        filters
    )

    start_time = perf_counter()

    results = engine.search(
        query=args.query,
        top_k=args.top_k,
        filters=filters,
        candidate_k=args.candidate_k,
        rerank=args.rerank,
        rerank_k=args.rerank_k,
        auto_filters=False
    )

    elapsed_time = perf_counter() - start_time

    print(f"\nЗапрос: {args.query}")

    print(
        f"Объявлений после фильтрации: "
        f"{len(eligible_indices)}"
    )

    print(f"Найдено результатов: {len(results)}")

    print(
        f"Reranking: "
        f"{'Включён' if args.rerank else 'Выключен'}"
    )

    print(
        f"Время поиска: "
        f"{elapsed_time * 1000:.2f} мс"
    )

    print_results(results)


if __name__ == "__main__":
    main()
