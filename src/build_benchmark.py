
import json
import random

from collections import Counter
from dataclasses import asdict

from config import (
    DOCUMENTS_PATH,
    EVALUATION_DATA_DIR,
    RANDOM_STATE
)

from build_documents import (
    load_documents,
    calculate_sha256
)

from query_filters import (
    SearchFilters,
    matches_filters,
    normalize_value
)


BENCHMARK_PATH = (
    EVALUATION_DATA_DIR / "search_benchmark.json"
)

SCENARIOS_PER_FAMILY = 6

DEV_SCENARIOS_PER_FAMILY = 2

MIN_RELEVANT = 3

PREFERRED_MAX_RELEVANT = 300

BUDGETS = [800, 1200, 1600, 2000]

AMENITY_TRANSLATIONS = {
    "pool": "бассейн",
    "parking": "парковка",
    "gym": "тренажёрный зал",
    "dishwasher": "посудомоечная машина",
    "fireplace": "камин",
    "elevator": "лифт",
    "playground": "детская площадка",
    "tennis": "теннисный корт",
    "storage": "место для хранения",
    "patio/deck": "терраса",
    "washer dryer": "стиральная и сушильная машины",
    "air conditioning": "кондиционер",
    "ac": "кондиционер",
    "internet access": "доступ в интернет",
    "refrigerator": "холодильник",
    "wood floors": "деревянные полы",
    "basketball": "баскетбольная площадка",
    "hot tub": "джакузи"
}

PET_TRANSLATIONS = {
    "dogs": "с собаками",
    "cats": "с кошками"
}

FAMILIES = [
    "city_bedrooms",
    "state_amenity",
    "amenity_pet",
    "state_budget_bedrooms"
]


def collect_candidates(documents):
    candidates = {
        family: Counter()
        for family in FAMILIES
    }

    for document in documents:
        metadata = document["metadata"]

        city = metadata["city"]
        state = metadata["state"]
        bedrooms = metadata["bedrooms"]
        price = metadata["price"]

        city = (
            normalize_value(city)
            if city
            else None
        )

        state = (
            normalize_value(state).upper()
            if state
            else None
        )

        valid_bedrooms = (
            bedrooms is not None
            and bedrooms == int(bedrooms)
            and 0 <= bedrooms <= 4
        )

        amenities = {
            normalize_value(value)
            for value in metadata["amenities"]
        }

        amenities = amenities.intersection(
            AMENITY_TRANSLATIONS
        )

        pets = {
            normalize_value(value)
            for value in metadata["pets_allowed"]
        }

        pets = pets.intersection(
            PET_TRANSLATIONS
        )

        if city and state and valid_bedrooms:
            filters = SearchFilters(
                city=city,
                state=state,
                bedrooms=int(bedrooms)
            )

            candidates["city_bedrooms"][filters] += 1

        if state:
            for amenity in amenities:
                filters = SearchFilters(
                    state=state,
                    amenities=(amenity,)
                )

                candidates["state_amenity"][filters] += 1

        for amenity in amenities:
            for pet in pets:
                filters = SearchFilters(
                    amenities=(amenity,),
                    pets=(pet,)
                )

                candidates["amenity_pet"][filters] += 1

        if state and valid_bedrooms:
            for budget in BUDGETS:
                if price <= budget:
                    filters = SearchFilters(
                        state=state,
                        bedrooms=int(bedrooms),
                        max_price=budget
                    )

                    candidates[
                        "state_budget_bedrooms"
                    ][filters] += 1

    return candidates


def bedroom_text(bedrooms, language):
    if language == "en":
        if bedrooms == 0:
            return "studio apartment"

        noun = (
            "bedroom"
            if bedrooms == 1
            else "bedrooms"
        )

        return f"apartment with {bedrooms} {noun}"

    if bedrooms == 0:
        return "квартира-студия"

    noun = (
        "спальней"
        if bedrooms == 1
        else "спальнями"
    )

    return f"квартира с {bedrooms} {noun}"


def build_queries(family, filters):
    if family == "city_bedrooms":
        city = filters.city.title()

        english = bedroom_text(
            filters.bedrooms,
            "en"
        )

        russian = bedroom_text(
            filters.bedrooms,
            "ru"
        )

        return {
            "en": (
                f"{english.capitalize()} "
                f"in {city}, {filters.state}"
            ),
            "ru": (
                f"{russian.capitalize()} "
                f"в городе {city}, "
                f"штат {filters.state}"
            )
        }

    if family == "state_amenity":
        amenity = filters.amenities[0]

        return {
            "en": (
                f"Apartment in {filters.state} "
                f"with {amenity}"
            ),
            "ru": (
                f"Квартира в штате {filters.state}: "
                f"{AMENITY_TRANSLATIONS[amenity]}"
            )
        }

    if family == "amenity_pet":
        amenity = filters.amenities[0]
        pet = filters.pets[0]

        return {
            "en": (
                f"Apartment with {amenity}, "
                f"{pet} allowed"
            ),
            "ru": (
                f"Квартира: "
                f"{AMENITY_TRANSLATIONS[amenity]}, "
                f"разрешено проживание "
                f"{PET_TRANSLATIONS[pet]}"
            )
        }

    if family == "state_budget_bedrooms":
        english = bedroom_text(
            filters.bedrooms,
            "en"
        )

        russian = bedroom_text(
            filters.bedrooms,
            "ru"
        )

        return {
            "en": (
                f"{english.capitalize()} "
                f"in {filters.state}, "
                f"up to {filters.max_price} USD "
                f"per month"
            ),
            "ru": (
                f"{russian.capitalize()} "
                f"в штате {filters.state}, "
                f"до {filters.max_price} долларов "
                f"в месяц"
            )
        }

    raise ValueError(
        f"Неизвестный сценарий: {family}"
    )


def select_scenarios(
    documents,
    family,
    candidates,
    rng
):
    options = [
        filters
        for filters, count in candidates.items()
        if count >= MIN_RELEVANT
    ]

    options.sort(
        key=lambda filters: json.dumps(
            asdict(filters),
            sort_keys=True
        )
    )

    rng.shuffle(options)

    options.sort(
        key=lambda filters: (
            candidates[filters] > PREFERRED_MAX_RELEVANT
        )
    )

    selected = []
    used_keys = set()

    for filters in options:
        if family == "state_budget_bedrooms":
            key = (
                filters.state,
                filters.bedrooms
            )
        else:
            key = filters

        if key in used_keys:
            continue

        relevant_ids = sorted(
            document["id"]
            for document in documents
            if matches_filters(
                document,
                filters
            )
        )

        if len(relevant_ids) < MIN_RELEVANT:
            continue

        selected.append({
            "filters": filters,
            "relevant_ids": relevant_ids
        })

        used_keys.add(key)

        if len(selected) == SCENARIOS_PER_FAMILY:
            break

    if len(selected) != SCENARIOS_PER_FAMILY:
        raise ValueError(
            f"Недостаточно сценариев: {family}. "
            f"Найдено: {len(selected)}."
        )

    rng.shuffle(selected)

    return selected


def build_benchmark():
    documents = load_documents()

    candidates = collect_candidates(
        documents
    )

    rng = random.Random(
        RANDOM_STATE
    )

    queries = []
    group_number = 0

    print(
        f"Документов в корпусе: {len(documents)}"
    )

    for family in FAMILIES:
        scenarios = select_scenarios(
            documents,
            family,
            candidates[family],
            rng
        )

        for index, scenario in enumerate(
            scenarios
        ):
            group_number += 1

            group_id = (
                f"scenario_{group_number:03d}"
            )

            split = (
                "dev"
                if index < DEV_SCENARIOS_PER_FAMILY
                else "test"
            )

            filters = scenario["filters"]

            query_texts = build_queries(
                family,
                filters
            )

            for language, text in query_texts.items():
                queries.append({
                    "query_id": (
                        f"{group_id}_{language}"
                    ),
                    "group_id": group_id,
                    "family": family,
                    "split": split,
                    "language": language,
                    "query": text,
                    "filters": asdict(filters),
                    "relevant_ids": (
                        scenario["relevant_ids"]
                    )
                })

    benchmark = {
        "version": 1,
        "random_state": RANDOM_STATE,
        "documents_count": len(documents),
        "documents_sha256": calculate_sha256(
            DOCUMENTS_PATH
        ),
        "labeling_method": "metadata_weak_supervision",
        "relevance_type": "binary",
        "scenarios_count": group_number,
        "queries_count": len(queries),
        "splits": dict(
            Counter(
                query["split"]
                for query in queries
            )
        ),
        "languages": dict(
            Counter(
                query["language"]
                for query in queries
            )
        ),
        "queries": queries
    }

    assert len(queries) == 48

    assert benchmark["splits"] == {
        "dev": 16,
        "test": 32
    }

    EVALUATION_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        BENCHMARK_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            benchmark,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    print("\nРаспределение запросов:")

    for split, count in benchmark["splits"].items():
        print(f"{split}: {count}")

    for language, count in benchmark["languages"].items():
        print(f"{language}: {count}")

    print("\nПримеры запросов:")

    for query in queries[:6]:
        print(
            f"{query['query_id']}: "
            f"{query['query']}"
        )

        print(
            f"Релевантных объявлений: "
            f"{len(query['relevant_ids'])}"
        )

    print(f"\nНабор сохранён: {BENCHMARK_PATH}")
    print("Формирование тестового набора завершено.")

    return benchmark


if __name__ == "__main__":
    build_benchmark()
