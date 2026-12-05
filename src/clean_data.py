
import html
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    REPORTS_DIR,
    create_directories
)


MISSING_TOKENS = {
    "",
    "nan",
    "null",
    "none",
    "n/a",
    "unknown"
}

NUMERIC_COLUMNS = [
    "price",
    "square_feet",
    "bedrooms",
    "bathrooms",
    "latitude",
    "longitude",
    "time"
]


def load_data():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Запустите python src/download_data.py"
        )

    return pd.read_csv(
        RAW_DATA_PATH,
        dtype={"id": "string"},
        keep_default_na=False,
        na_values=[""],
        low_memory=False
    )


def normalize_text(value):
    if pd.isna(value):
        return None

    text = html.unescape(str(value))

    text = unicodedata.normalize(
        "NFC",
        text
    )

    text = re.sub(
        r"[\x00-\x1f\x7f]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    if text.casefold() in MISSING_TOKENS:
        return None

    return text


def normalize_list(value):
    text = normalize_text(value)

    if text is None:
        return None

    items = {
        item.strip().casefold()
        for item in text.split(",")
        if item.strip().casefold() not in MISSING_TOKENS
    }

    if not items:
        return None

    return ",".join(sorted(items))


def normalize_text_columns(df):
    result = df.copy()

    text_columns = [
        column
        for column in result.columns
        if column not in NUMERIC_COLUMNS
    ]

    for column in text_columns:
        result[column] = (
            result[column]
            .map(normalize_text)
            .astype("string")
        )

    for column in ["amenities", "pets_allowed"]:
        result[column] = (
            result[column]
            .map(normalize_list)
            .astype("string")
        )

    result["currency"] = (
        result["currency"].str.upper()
    )

    result["state"] = (
        result["state"].str.upper()
    )

    for column in [
        "category",
        "fee",
        "has_photo",
        "price_type"
    ]:
        result[column] = (
            result[column].str.lower()
        )

    return result


def normalize_numeric_columns(df):
    result = df.copy()

    invalid_counts = {}

    for column in NUMERIC_COLUMNS:
        original = result[column]

        values = pd.to_numeric(
            original,
            errors="coerce"
        ).astype("float64")

        values = values.where(
            np.isfinite(values)
        )

        if column in ["price", "square_feet", "time"]:
            values = values.where(
                values.gt(0)
            )

        if column in ["bedrooms", "bathrooms"]:
            values = values.where(
                values.ge(0)
            )

        if column == "latitude":
            values = values.where(
                values.between(-90, 90)
            )

        if column == "longitude":
            values = values.where(
                values.between(-180, 180)
            )

        invalid_counts[column] = int(
            (
                original.notna()
                & values.isna()
            ).sum()
        )

        result[column] = values

    return result, invalid_counts


def remove_invalid_records(df):
    result = df.copy()

    removed = {}

    masks = {
        "missing_id": lambda data: data["id"].isna(),
        "empty_text": lambda data: (
            data["title"].isna()
            & data["body"].isna()
        ),
        "unsupported_currency": lambda data: (
            data["currency"]
            .ne("USD")
            .fillna(True)
        ),
        "unsupported_price_type": lambda data: (
            data["price_type"]
            .ne("monthly")
            .fillna(True)
        ),
        "invalid_price": lambda data: (
            data["price"].isna()
        )
    }

    for name, build_mask in masks.items():
        mask = build_mask(result)

        removed[name] = int(mask.sum())

        result = result.loc[
            ~mask
        ].copy()

    return result, removed


def remove_duplicates(df):
    result = df.drop_duplicates().copy()

    removed_count = len(df) - len(result)

    if result["id"].duplicated().any():
        raise ValueError(
            "Обнаружены конфликтующие объявления "
            "с одинаковыми идентификаторами."
        )

    return result, removed_count


def count_text_duplicates(df):
    titles = (
        df["title"]
        .fillna("")
        .str.casefold()
    )

    bodies = (
        df["body"]
        .fillna("")
        .str.casefold()
    )

    pairs = pd.DataFrame({
        "title": titles,
        "body": bodies
    })

    pairs = pairs.loc[
        pairs["body"].ne("")
    ]

    return {
        "duplicate_bodies": int(
            pairs["body"].duplicated().sum()
        ),
        "duplicate_title_body_pairs": int(
            pairs.duplicated().sum()
        )
    }


def validate_clean_data(df):
    if df.empty:
        raise ValueError(
            "После очистки не осталось объявлений."
        )

    assert df["id"].notna().all()
    assert df["id"].is_unique

    assert (
        df["title"].notna()
        | df["body"].notna()
    ).all()

    assert df["currency"].eq("USD").all()
    assert df["price_type"].eq("monthly").all()

    assert df["price"].notna().all()
    assert df["price"].gt(0).all()

    assert df.duplicated().sum() == 0

    for column in NUMERIC_COLUMNS:
        values = df[column].dropna()

        assert np.isfinite(values).all()

    for column in ["bedrooms", "bathrooms"]:
        assert df[column].dropna().ge(0).all()

    assert df["square_feet"].dropna().gt(0).all()


def create_missing_report(original, cleaned):
    report = pd.DataFrame({
        "column": original.columns,
        "missing_before": (
            original.isna().sum().to_numpy()
        ),
        "missing_after": (
            cleaned.isna().sum().to_numpy()
        )
    })

    report["percent_before"] = (
        report["missing_before"]
        / len(original)
        * 100
    )

    report["percent_after"] = (
        report["missing_after"]
        / len(cleaned)
        * 100
    )

    return report.sort_values(
        "percent_after",
        ascending=False
    ).reset_index(drop=True)


def save_reports(
    original,
    cleaned,
    removed,
    duplicate_count,
    invalid_counts
):
    reports_path = REPORTS_DIR / "cleaning"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {
        "rows_before": len(original),
        "rows_after": len(cleaned),
        "rows_removed": len(original) - len(cleaned),
        "retention_percent": float(
            len(cleaned) / len(original) * 100
        ),
        "columns_before": len(original.columns),
        "columns_after": len(cleaned.columns),
        "removed_by_reason": {
            **removed,
            "full_duplicates": duplicate_count
        },
        "invalid_numeric_values": invalid_counts,
        "missing_cells_before": int(
            original.isna().sum().sum()
        ),
        "missing_cells_after": int(
            cleaned.isna().sum().sum()
        ),
        "unique_ids": int(
            cleaned["id"].nunique()
        ),
        "unique_cities": int(
            cleaned["cityname"].nunique()
        ),
        "unique_states": int(
            cleaned["state"].nunique()
        ),
        "remaining_text_duplicates": (
            count_text_duplicates(cleaned)
        ),
        "price_statistics": {
            "min": float(cleaned["price"].min()),
            "max": float(cleaned["price"].max()),
            "mean": float(cleaned["price"].mean()),
            "median": float(cleaned["price"].median())
        }
    }

    assert sum(
        summary["removed_by_reason"].values()
    ) == summary["rows_removed"]

    with open(
        reports_path / "cleaning_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    missing_report = create_missing_report(
        original,
        cleaned
    )

    missing_report.to_csv(
        reports_path / "missing_values_comparison.csv",
        index=False
    )

    data_types = pd.DataFrame({
        "column": original.columns,
        "dtype_before": (
            original.dtypes.astype(str).to_numpy()
        ),
        "dtype_after": (
            cleaned.dtypes.astype(str).to_numpy()
        )
    })

    data_types.to_csv(
        reports_path / "data_types.csv",
        index=False
    )

    return summary, missing_report


def clean_data():
    create_directories()

    original = load_data()

    print("Начата очистка данных.")
    print(f"Исходное количество объявлений: {len(original)}")

    cleaned = normalize_text_columns(original)

    cleaned, invalid_counts = (
        normalize_numeric_columns(cleaned)
    )

    cleaned, removed = (
        remove_invalid_records(cleaned)
    )

    cleaned, duplicate_count = (
        remove_duplicates(cleaned)
    )

    cleaned = cleaned.reset_index(
        drop=True
    )

    validate_clean_data(cleaned)

    cleaned.to_csv(
        PROCESSED_DATA_PATH,
        index=False,
        encoding="utf-8"
    )

    summary, missing_report = save_reports(
        original,
        cleaned,
        removed,
        duplicate_count,
        invalid_counts
    )

    print("\nРезультаты очистки:")

    print(
        f"Объявлений до очистки: "
        f"{summary['rows_before']}"
    )

    print(
        f"Объявлений после очистки: "
        f"{summary['rows_after']}"
    )

    print(
        f"Удалено объявлений: "
        f"{summary['rows_removed']}"
    )

    print(
        f"Сохранено данных: "
        f"{summary['retention_percent']:.2f}%"
    )

    print("\nПричины удаления записей:")

    for name, count in summary["removed_by_reason"].items():
        print(f"{name}: {count}")

    print("\nНекорректные числовые значения:")

    for column, count in invalid_counts.items():
        print(f"{column}: {count}")

    print("\nСтатистика стоимости аренды:")

    for name, value in summary["price_statistics"].items():
        print(f"{name}: ${value:,.2f}")

    print("\nСравнение пропущенных значений:")

    print(
        missing_report.round(2)
        .to_string(index=False)
    )

    print("\nПервые пять очищенных объявлений:")

    print(
        cleaned[
            [
                "id",
                "title",
                "price",
                "bedrooms",
                "cityname",
                "state"
            ]
        ].head().to_string(index=False)
    )

    print(f"\nДанные сохранены: {PROCESSED_DATA_PATH}")
    print("Очистка данных успешно завершена.")
    print("Все проверки пройдены.")

    return cleaned


if __name__ == "__main__":
    clean_data()
