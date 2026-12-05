
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVALUATION_DATA_DIR = DATA_DIR / "evaluation"

MODELS_DIR = PROJECT_ROOT / "models"
INDEXES_DIR = PROJECT_ROOT / "indexes"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/555/"
    "apartment+for+rent+classified.zip"
)

DATASET_ARCHIVE_NAME = "apartments_for_rent_classified_10K.7z"

RAW_DATA_PATH = RAW_DATA_DIR / "apartments.csv"

PROCESSED_DATA_PATH = (
    PROCESSED_DATA_DIR / "apartments_clean.csv"
)

DOCUMENTS_PATH = (
    PROCESSED_DATA_DIR / "documents.jsonl"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-small"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:3b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

TOP_K = int(os.getenv("TOP_K", "10"))

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))


def create_directories():
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EVALUATION_DATA_DIR,
        MODELS_DIR,
        INDEXES_DIR,
        REPORTS_DIR
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


def main():
    create_directories()

    print("Конфигурация проекта успешно загружена.")
    print(f"Корневая директория: {PROJECT_ROOT}")
    print(f"Модель эмбеддингов: {EMBEDDING_MODEL}")
    print(f"Языковая модель: {LLM_MODEL}")
    print(f"Адрес Ollama: {OLLAMA_BASE_URL}")
    print(f"Количество результатов поиска: {TOP_K}")
    print(f"Размер пакета: {BATCH_SIZE}")
    print(f"Random state: {RANDOM_STATE}")
    print("Все директории созданы.")


if __name__ == "__main__":
    main()
