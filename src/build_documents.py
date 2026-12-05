
import hashlib
import json
import math

import pandas as pd

from config import (
    PROCESSED_DATA_PATH,
    DOCUMENTS_PATH,
    REPORTS_DIR,
    create_directories
)


def load_clean_data():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            "Запустите python src/clean_data.py"
        )

    return pd.read_csv(
        PROCESSED_DATA_PATH,
        dtype="string",
        keep_default_na=False,
        na_values=[""]
    )


def get_text(value):
    if pd.isna(value):
        return None

    text = str(value).strip()

    return text if text else None


def get_number(value):
    if pd.isna(value):
        return None

    number = float(value)

    if not math.isfinite(number):
        return None

    if number.is_integer():
        return int(number)

    return number


def get_list(value):
    text = get_text(value)

    if text is None:
        return []

    return [
        item.strip()
        for item in text.split(",")
        if item.strip()
    ]


def build_metadata(row):
    return {
        "title": get_text(row["title"]),
        "body": get_text(row["body"]),
        "category": get_text(row["category"]),
        "price": get_number(row["price"]),
        "currency": get_text(row["currency"]),
        "price_type": get_text(row["price_type"]),
        "square_feet": get_number(row["square_feet"]),
        "bedrooms": get_number(row["bedrooms"]),
        "bathrooms": get_number(row["bathrooms"]),
        "city": get_text(row["cityname"]),
        "state": get_text(row["state"]),
        "amenities": get_list(row["amenities"]),
        "pets_allowed": get_list(row["pets_allowed"]),
        "fee": get_text(row["fee"]),
        "has_photo": get_text(row["has_photo"]),
        "latitude": get_number(row["latitude"]),
        "longitude": get_number(row["longitude"]),
        "source": get_text(row["source"]),
        "timestamp": get_number(row["time"])
    }


def build_document_text(metadata):
    parts = []

    if metadata["title"]:
        parts.append(
            f"Title: {metadata['title']}"
        )

    if metadata["body"]:
        parts.append(
            f"Description: {metadata['body']}"
        )

    location = ", ".join(
        value
        for value in [
            metadata["city"],
            metadata["state"]
        ]
        if value is not None
    )

    if location:
        parts.append(
            f"Location: {location}"
        )

    if metadata["price"] is not None:
        parts.append(
            f"Monthly rent: "
            f"{metadata['price']} "
            f"{metadata['currency']}"
        )

    if metadata["bedrooms"] is not None:
        parts.append(
            f"Bedrooms: {metadata['bedrooms']}"
        )

    if metadata["bathrooms"] is not None:
        parts.append(
            f"Bathrooms: {metadata['bathrooms']}"
        )

    if metadata["square_feet"] is not None:
        parts.append(
            f"Area: {metadata['square_feet']} "
            f"square feet"
        )

    if metadata["amenities"]:
        amenities = ", ".join(
            metadata["amenities"]
        )

        parts.append(
            f"Amenities: {amenities}"
        )

    if metadata["pets_allowed"]:
        pets = ", ".join(
            metadata["pets_allowed"]
        )

        parts.append(
            f"Pets allowed: {pets}"
        )

    if metadata["fee"] is not None:
        parts.append(
            f"Fee: {metadata['fee']}"
        )

    return "\n".join(parts)


def build_document(row):
    metadata = build_metadata(row)

    return {
        "id": get_text(row["id"]),
        "text": build_document_text(metadata),
        "metadata": metadata
    }


def validate_documents(documents):
    if not documents:
        raise ValueError(
            "Корпус документов пуст."
        )

    ids = set()

    for document in documents:
        document_id = document["id"]
        text = document["text"]
        metadata = document["metadata"]

        if not document_id:
            raise ValueError(
                "Документ без идентификатора."
            )

        if document_id in ids:
            raise ValueError(
                f"Повторяющийся ID: {document_id}"
            )

        ids.add(document_id)

        if not text.strip():
            raise ValueError(
                f"Пустой документ: {document_id}"
            )

        if not (
            metadata["title"]
            or metadata["body"]
        ):
            raise ValueError(
                f"Отсутствует содержимое: {document_id}"
            )

        price = metadata["price"]

        if price is None or price <= 0:
            raise ValueError(
                f"Некорректная цена: {document_id}"
            )

        if metadata["currency"] != "USD":
            raise ValueError(
                f"Некорректная валюта: {document_id}"
            )

        if metadata["price_type"] != "monthly":
            raise ValueError(
                f"Некорректный период оплаты: "
                f"{document_id}"
            )

        for field in [
            "amenities",
            "pets_allowed"
        ]:
            if not isinstance(metadata[field], list):
                raise TypeError(
                    f"Некорректное поле: {field}"
                )


def save_documents(documents):
    temporary_path = DOCUMENTS_PATH.with_suffix(
        ".jsonl.tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:
        for document in documents:
            line = json.dumps(
                document,
                ensure_ascii=False,
                allow_nan=False
            )

            file.write(line + "\n")

    temporary_path.replace(DOCUMENTS_PATH)


def load_documents():
    if not DOCUMENTS_PATH.exists():
        raise FileNotFoundError(
            "Запустите python src/build_documents.py"
        )

    documents = []

    with open(
        DOCUMENTS_PATH,
        encoding="utf-8"
    ) as file:
        for line in file:
            if line.strip():
                documents.append(
                    json.loads(line)
                )

    validate_documents(documents)

    return documents


def calculate_text_statistics(documents):
    texts = pd.Series(
        [document["text"] for document in documents],
        dtype="string"
    )

    char_counts = texts.str.len()

    word_counts = (
        texts.str.split()
        .str.len()
    )

    statistics = []

    for name, values in [
        ("characters", char_counts),
        ("words", word_counts)
    ]:
        statistics.append({
            "metric": name,
            "min": int(values.min()),
            "max": int(values.max()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=0)),
            "p95": float(values.quantile(0.95))
        })

    return pd.DataFrame(statistics)


def calculate_metadata_coverage(documents):
    fields = documents[0]["metadata"].keys()

    coverage = {}

    for field in fields:
        available = sum(
            document["metadata"][field]
            not in (None, "", [])
            for document in documents
        )

        coverage[field] = {
            "available": available,
            "missing": len(documents) - available,
            "coverage_percent": (
                available / len(documents) * 100
            )
        }

    return coverage


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def save_reports(documents, source_rows):
    reports_path = REPORTS_DIR / "documents"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    statistics = calculate_text_statistics(
        documents
    )

    coverage = calculate_metadata_coverage(
        documents
    )

    unique_texts = len({
        document["text"]
        for document in documents
    })

    summary = {
        "source_rows": source_rows,
        "documents_count": len(documents),
        "unique_ids": len({
            document["id"]
            for document in documents
        }),
        "unique_texts": unique_texts,
        "duplicate_texts": (
            len(documents) - unique_texts
        ),
        "empty_documents": sum(
            not document["text"].strip()
            for document in documents
        ),
        "text_statistics": statistics.to_dict(
            orient="records"
        ),
        "metadata_coverage": coverage,
        "format": "jsonl",
        "encoding": "utf-8",
        "source_sha256": calculate_sha256(
            PROCESSED_DATA_PATH
        ),
        "documents_sha256": calculate_sha256(
            DOCUMENTS_PATH
        ),
        "file_size_bytes": (
            DOCUMENTS_PATH.stat().st_size
        )
    }

    with open(
        reports_path / "documents_summary.json",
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

    statistics.to_csv(
        reports_path / "text_statistics.csv",
        index=False
    )

    return summary, statistics


def build_documents():
    create_directories()

    df = load_clean_data()

    print("Начато формирование документов.")
    print(f"Количество объявлений: {len(df)}")

    documents = [
        build_document(row)
        for row in df.to_dict(orient="records")
    ]

    validate_documents(documents)

    if len(documents) != len(df):
        raise ValueError(
            "Количество документов не соответствует "
            "количеству объявлений."
        )

    save_documents(documents)

    restored_documents = load_documents()

    if restored_documents != documents:
        raise ValueError(
            "Ошибка сохранения и загрузки документов."
        )

    summary, statistics = save_reports(
        documents,
        len(df)
    )

    print("\nРезультаты формирования корпуса:")

    print(
        f"Документов: "
        f"{summary['documents_count']}"
    )

    print(
        f"Уникальных идентификаторов: "
        f"{summary['unique_ids']}"
    )

    print(
        f"Уникальных текстов: "
        f"{summary['unique_texts']}"
    )

    print(
        f"Повторяющихся текстов: "
        f"{summary['duplicate_texts']}"
    )

    print(
        f"Пустых документов: "
        f"{summary['empty_documents']}"
    )

    print("\nСтатистика длины документов:")

    print(
        statistics.round(2)
        .to_string(index=False)
    )

    print("\nЗаполненность метаданных:")

    for field, info in summary[
        "metadata_coverage"
    ].items():
        print(
            f"{field}: "
            f"{info['coverage_percent']:.2f}%"
        )

    print("\nПример документа:")

    print(
        json.dumps(
            documents[0],
            ensure_ascii=False,
            indent=4
        )
    )

    size_mb = (
        summary["file_size_bytes"]
        / 1024
        / 1024
    )

    print(f"\nРазмер корпуса: {size_mb:.2f} МБ")
    print(f"Документы сохранены: {DOCUMENTS_PATH}")
    print("Формирование корпуса успешно завершено.")
    print("Все проверки пройдены.")

    return documents


if __name__ == "__main__":
    build_documents()
