
import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import py7zr
import requests

from config import (
    DATASET_URL,
    DATASET_ARCHIVE_NAME,
    RAW_DATA_PATH,
    REPORTS_DIR,
    create_directories
)


EXPECTED_ROWS = 10000

EXPECTED_COLUMNS = [
    "id",
    "category",
    "title",
    "body",
    "amenities",
    "bathrooms",
    "bedrooms",
    "currency",
    "fee",
    "has_photo",
    "pets_allowed",
    "price",
    "price_display",
    "price_type",
    "square_feet",
    "address",
    "cityname",
    "state",
    "latitude",
    "longitude",
    "source",
    "time"
]


def download_archive():
    print("Скачивание датасета...", flush=True)

    response = requests.get(
        DATASET_URL,
        timeout=(15, 120)
    )

    response.raise_for_status()

    content = response.content

    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise ValueError(
            "Скачанный файл не является ZIP-архивом."
        )

    print(
        f"Размер архива: "
        f"{len(content) / 1024 / 1024:.2f} МБ"
    )

    return content


def extract_dataset_archive(content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        matches = [
            name
            for name in archive.namelist()
            if Path(name).name == DATASET_ARCHIVE_NAME
        ]

        if len(matches) != 1:
            raise FileNotFoundError(
                f"Архив не найден: {DATASET_ARCHIVE_NAME}"
            )

        return archive.read(matches[0])


def extract_csv(content):
    with tempfile.TemporaryDirectory() as temp_dir:
        with py7zr.SevenZipFile(
            io.BytesIO(content),
            mode="r"
        ) as archive:
            csv_files = [
                name
                for name in archive.getnames()
                if Path(name).suffix.lower() == ".csv"
            ]

            if len(csv_files) != 1:
                raise ValueError(
                    "В архиве должен быть один CSV-файл."
                )

            csv_name = csv_files[0]

            if (
                Path(csv_name).is_absolute()
                or ".." in Path(csv_name).parts
            ):
                raise ValueError(
                    "Некорректный путь внутри архива."
                )

            archive.extract(
                path=temp_dir,
                targets=[csv_name]
            )

        csv_path = Path(temp_dir) / csv_name

        return csv_path.read_bytes()


def read_source_csv(content):
    encodings = [
        "utf-8-sig",
        "cp1252",
        "latin-1"
    ]

    for encoding in encodings:
        try:
            df = pd.read_csv(
                io.BytesIO(content),
                sep=";",
                encoding=encoding,
                low_memory=False
            )

            return df, encoding

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "Не удалось определить кодировку CSV."
    )


def validate_dataset(df):
    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Отсутствуют столбцы: "
            + ", ".join(missing_columns)
        )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Ожидалось {EXPECTED_ROWS} объявлений, "
            f"получено {len(df)}."
        )

    if len(df.columns) != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"Некорректное количество столбцов: "
            f"{len(df.columns)}"
        )

    if df["id"].isna().any():
        raise ValueError(
            "Обнаружены отсутствующие идентификаторы."
        )

    for column in ["price", "square_feet"]:
        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if values.isna().any():
            raise ValueError(
                f"Некорректные значения в столбце {column}."
            )

    print("Проверка структуры датасета пройдена.")


def save_dataset_info(df, encoding, source_hash):
    reports_path = REPORTS_DIR / "data"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    info = {
        "dataset": "Apartment for Rent Classified",
        "source": DATASET_URL,
        "doi": "10.24432/C5X623",
        "license": "CC BY 4.0",
        "archive": DATASET_ARCHIVE_NAME,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "unique_ids": int(df["id"].nunique()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {
            column: int(count)
            for column, count in df.isna().sum().items()
        },
        "source_encoding": encoding,
        "saved_encoding": "utf-8",
        "source_separator": ";",
        "saved_separator": ",",
        "source_sha256": source_hash,
        "saved_sha256": hashlib.sha256(
            RAW_DATA_PATH.read_bytes()
        ).hexdigest(),
        "file_size_bytes": RAW_DATA_PATH.stat().st_size
    }

    report_path = reports_path / "dataset_info.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            info,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Отчёт сохранён: {report_path}")


def download_dataset(force=False):
    create_directories()

    if RAW_DATA_PATH.exists() and not force:
        print("Датасет уже существует.")

        df = pd.read_csv(
            RAW_DATA_PATH,
            low_memory=False
        )

        validate_dataset(df)

        if (REPORTS_DIR / "data" / "dataset_info.json").exists():
            print(f"Количество объявлений: {len(df)}")
            print(f"Количество столбцов: {len(df.columns)}")

            return df

        print("Отчёт отсутствует. Повторная загрузка.")

    archive_content = download_archive()

    print("Извлечение архива на 10 000 объявлений...")

    dataset_archive = extract_dataset_archive(
        archive_content
    )

    print("Распаковка CSV-файла...")

    csv_content = extract_csv(dataset_archive)

    df, encoding = read_source_csv(csv_content)

    validate_dataset(df)

    df.to_csv(
        RAW_DATA_PATH,
        index=False,
        encoding="utf-8"
    )

    source_hash = hashlib.sha256(
        csv_content
    ).hexdigest()

    save_dataset_info(
        df,
        encoding,
        source_hash
    )

    print("\nИнформация о датасете:")
    print(f"Количество объявлений: {len(df)}")
    print(f"Количество столбцов: {len(df.columns)}")
    print(f"Уникальные идентификаторы: {df['id'].nunique()}")
    print(f"Дубликаты строк: {df.duplicated().sum()}")
    print(f"Исходная кодировка: {encoding}")

    print("\nПропущенные значения:")
    print(df.isna().sum().to_string())

    print("\nПервые пять объявлений:")
    print(
        df[
            ["id", "title", "price", "cityname", "state"]
        ].head().to_string(index=False)
    )

    print(f"\nДатасет сохранён: {RAW_DATA_PATH}")
    print("Загрузка датасета успешно завершена.")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Загрузка объявлений недвижимости"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Принудительно скачать датасет заново"
    )

    args = parser.parse_args()

    download_dataset(force=args.force)


if __name__ == "__main__":
    main()
