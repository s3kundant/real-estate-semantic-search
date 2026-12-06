
import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, BATCH_SIZE, MODELS_DIR


LOCAL_MODEL_PATH = MODELS_DIR / "e5_encoder"

EMBEDDING_DIMENSION = 384

MAX_SEQUENCE_LENGTH = 512

DEFAULT_BATCH_SIZE = min(BATCH_SIZE, 16)


def resolve_device(device="auto"):
    if device == "auto":
        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "Устройство MPS недоступно."
            )

    if device not in {"cpu", "mps"}:
        raise ValueError(
            f"Неподдерживаемое устройство: {device}"
        )

    return device


class EmbeddingModel:

    def __init__(
        self,
        device="auto",
        batch_size=DEFAULT_BATCH_SIZE,
        local=False
    ):
        if batch_size <= 0:
            raise ValueError(
                "Размер пакета должен быть положительным."
            )

        self.device = resolve_device(device)
        self.batch_size = batch_size

        if local:
            if not LOCAL_MODEL_PATH.exists():
                raise FileNotFoundError(
                    "Локальная модель не найдена. "
                    "Постройте семантический индекс."
                )

            model_source = str(LOCAL_MODEL_PATH)

        else:
            model_source = EMBEDDING_MODEL

        print(
            f"Загрузка модели: {model_source}",
            flush=True
        )

        print(f"Устройство: {self.device}")

        self.model = SentenceTransformer(
            model_source,
            device=self.device,
            trust_remote_code=False
        )

        self.model.max_seq_length = MAX_SEQUENCE_LENGTH

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        if self.dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Ожидалась размерность "
                f"{EMBEDDING_DIMENSION}, "
                f"получена {self.dimension}."
            )

    def encode(self, texts, prefix, show_progress=False):
        if prefix not in {"query", "passage"}:
            raise ValueError(
                "Некорректный префикс E5."
            )

        if not texts:
            raise ValueError(
                "Список текстов не может быть пустым."
            )

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Обнаружен пустой или некорректный текст."
            )

        prepared = [
            f"{prefix}: {text.strip()}"
            for text in texts
        ]

        embeddings = self.model.encode(
            prepared,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
            prompt=""
        )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.shape != (
            len(texts),
            self.dimension
        ):
            raise ValueError(
                "Некорректная размерность эмбеддингов."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Обнаружены некорректные эмбеддинги."
            )

        norms = np.linalg.norm(
            embeddings,
            axis=1
        )

        np.testing.assert_allclose(
            norms,
            np.ones(len(texts)),
            rtol=1e-4,
            atol=1e-4
        )

        return embeddings

    def encode_documents(
        self,
        texts,
        show_progress=True
    ):
        return self.encode(
            texts,
            prefix="passage",
            show_progress=show_progress
        )

    def encode_queries(self, queries):
        return self.encode(
            queries,
            prefix="query",
            show_progress=False
        )

    def encode_query(self, query):
        return self.encode_queries([query])

    def save(self):
        LOCAL_MODEL_PATH.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model.save_pretrained(
            str(LOCAL_MODEL_PATH)
        )

        print(
            f"Модель сохранена: {LOCAL_MODEL_PATH}"
        )
