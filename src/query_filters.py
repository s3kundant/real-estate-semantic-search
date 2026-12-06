
import math
import re
from dataclasses import dataclass, fields

import numpy as np


NUMBER_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

MONEY_PATTERN = (
    rf"(?:\$\s*(?P<leading>{NUMBER_PATTERN})"
    rf"|(?P<trailing>{NUMBER_PATTERN})\s*"
    r"(?:usd\b|dollars?\b|доллар(?:ов|а)?\b))"
)


@dataclass(frozen=True)
class SearchFilters:
    min_price: float | None = None
    max_price: float | None = None
    bedrooms: int | None = None
    min_bathrooms: float | None = None
    min_area: float | None = None
    city: str | None = None
    state: str | None = None
    amenities: tuple[str, ...] = ()
    pets: tuple[str, ...] = ()

    def __post_init__(self):
        numeric_fields = [
            self.min_price,
            self.max_price,
            self.bedrooms,
            self.min_bathrooms,
            self.min_area
        ]

        for value in numeric_fields:
            if value is not None:
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        "Некорректное значение фильтра."
                    )

        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError(
                "Минимальная цена превышает максимальную."
            )

        if (
            self.bedrooms is not None
            and int(self.bedrooms) != self.bedrooms
        ):
            raise ValueError(
                "Количество спален должно быть целым."
            )


def normalize_value(value):
    return " ".join(
        str(value).casefold().split()
    )


def parse_money(query, prefixes):
    pattern = (
        rf"(?:{prefixes})\s*"
        rf"{MONEY_PATTERN}(?![\d.,])"
    )

    matches = re.finditer(
        pattern,
        query,
        flags=re.IGNORECASE
    )

    values = []

    for match in matches:
        raw = (
            match.group("leading")
            or match.group("trailing")
        )

        values.append(
            float(raw.replace(",", ""))
        )

    return values


def parse_query_filters(query):
    max_prices = parse_money(
        query,
        r"\b(?:under|up to|at most|maximum|"
        r"no more than|до|не более|не дороже)"
    )

    min_prices = parse_money(
        query,
        r"\b(?:over|at least|minimum|"
        r"от|не менее)"
    )

    bedrooms_match = re.search(
        r"\b(?:exactly|ровно)\s+(\d+)\s*"
        r"(?:bedrooms?|bedroom|спальн[а-яё]*)\b",
        query,
        flags=re.IGNORECASE
    )

    bedrooms = (
        int(bedrooms_match.group(1))
        if bedrooms_match
        else None
    )

    return SearchFilters(
        min_price=max(min_prices) if min_prices else None,
        max_price=min(max_prices) if max_prices else None,
        bedrooms=bedrooms
    )


def resolve_filters(
    query,
    explicit=None,
    auto_filters=True
):
    explicit = explicit or SearchFilters()

    detected = (
        parse_query_filters(query)
        if auto_filters
        else SearchFilters()
    )

    values = {}

    for field in fields(SearchFilters):
        name = field.name

        explicit_value = getattr(
            explicit,
            name
        )

        detected_value = getattr(
            detected,
            name
        )

        if isinstance(explicit_value, tuple):
            values[name] = (
                explicit_value or detected_value
            )
        else:
            values[name] = (
                explicit_value
                if explicit_value is not None
                else detected_value
            )

    return SearchFilters(**values)


def matches_filters(document, filters):
    metadata = document["metadata"]

    numeric_conditions = [
        (
            "price",
            filters.min_price,
            lambda value, limit: value >= limit
        ),
        (
            "price",
            filters.max_price,
            lambda value, limit: value <= limit
        ),
        (
            "bedrooms",
            filters.bedrooms,
            lambda value, limit: value == limit
        ),
        (
            "bathrooms",
            filters.min_bathrooms,
            lambda value, limit: value >= limit
        ),
        (
            "square_feet",
            filters.min_area,
            lambda value, limit: value >= limit
        )
    ]

    for field, limit, compare in numeric_conditions:
        if limit is None:
            continue

        value = metadata.get(field)

        if value is None:
            return False

        if not compare(value, limit):
            return False

    text_conditions = [
        ("city", filters.city),
        ("state", filters.state)
    ]

    for field, expected in text_conditions:
        if expected is None:
            continue

        value = metadata.get(field)

        if value is None:
            return False

        if normalize_value(value) != normalize_value(expected):
            return False

    list_conditions = [
        ("amenities", filters.amenities),
        ("pets_allowed", filters.pets)
    ]

    for field, required in list_conditions:
        if not required:
            continue

        available = {
            normalize_value(value)
            for value in metadata.get(field, [])
        }

        required_values = {
            normalize_value(value)
            for value in required
        }

        if not required_values.issubset(available):
            return False

    return True


def get_eligible_indices(documents, filters):
    return np.asarray(
        [
            index
            for index, document in enumerate(documents)
            if matches_filters(document, filters)
        ],
        dtype=np.int64
    )


def rank_positions(
    scores,
    eligible_indices,
    top_k,
    positive_only=False
):
    if top_k <= 0:
        raise ValueError(
            "top_k должен быть положительным."
        )

    scores = np.asarray(scores)

    if scores.ndim != 1:
        raise ValueError(
            "Ожидается одномерный массив оценок."
        )

    indices = np.asarray(
        eligible_indices,
        dtype=np.int64
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Обнаружены некорректные оценки."
        )

    if positive_only:
        indices = indices[
            scores[indices] > 0
        ]

    order = np.argsort(
        -scores[indices],
        kind="stable"
    )

    return indices[order[:top_k]]
