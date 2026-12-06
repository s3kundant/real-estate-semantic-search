import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import torch

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer
)

from config import MODELS_DIR
from embedding_model import resolve_device

RERANKER_MODEL = (
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)

RERANKER_BATCH_SIZE = 1

RERANKER_MAX_LENGTH = 384

class SearchReranker:

    def __init__(
        self,
        device="cpu",
        batch_size=RERANKER_BATCH_SIZE
    ):
        if batch_size <= 0:
            raise ValueError(
                "Размер пакета должен быть положительным."
            )

        self.device = resolve_device(device)
        self.batch_size = batch_size

        cache_path = MODELS_DIR / "reranker_cache"

        cache_path.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            f"Загрузка Cross-Encoder: {RERANKER_MODEL}",
            flush=True
        )

        print(f"Устройство: {self.device}")

        print(
            "Загрузка токенизатора...",
            flush=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            RERANKER_MODEL,
            cache_dir=str(cache_path),
            use_fast=False,
            trust_remote_code=False
        )

        print(
            "Загрузка модели...",
            flush=True
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                RERANKER_MODEL,
                cache_dir=str(cache_path),
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.float32
            )
        )

        self.model.eval()

        self.model.to(
            self.device
        )

        print(
            "Cross-Encoder успешно загружен."
        )

    def predict_batch(
        self,
        query,
        documents
    ):
        queries = [
            query
            for _ in documents
        ]

        texts = [
            document["text"]
            for document in documents
        ]

        features = self.tokenizer(
            queries,
            texts,
            padding=True,
            truncation=True,
            max_length=RERANKER_MAX_LENGTH,
            return_tensors="pt"
        )

        features = {
            name: value.to(self.device)
            for name, value in features.items()
        }

        with torch.inference_mode():
            output = self.model(
                **features
            )

        logits = output.logits

        if (
            logits.ndim != 2
            or logits.shape[1] != 1
        ):
            raise ValueError(
                "Cross-Encoder вернул "
                "некорректную размерность."
            )

        scores = (
            logits[:, 0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        return scores

    def get_scores(
        self,
        query,
        documents
    ):
        query = query.strip()

        if not query:
            raise ValueError(
                "Поисковый запрос не может быть пустым."
            )

        if not documents:
            return np.empty(
                0,
                dtype=np.float32
            )

        batches = []

        for start in range(
            0,
            len(documents),
            self.batch_size
        ):
            end = start + self.batch_size

            batch = documents[
                start:end
            ]

            scores = self.predict_batch(
                query,
                batch
            )

            batches.append(scores)

        scores = np.concatenate(
            batches
        )

        if len(scores) != len(documents):
            raise ValueError(
                "Некорректное количество "
                "оценок Cross-Encoder."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Обнаружены некорректные "
                "оценки Cross-Encoder."
            )

        return scores

    def rerank(
        self,
        query,
        results,
        top_k
    ):
        if top_k <= 0:
            raise ValueError(
                "top_k должен быть положительным."
            )

        if not results:
            return []

        scores = self.get_scores(
            query,
            results
        )

        order = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        reranked = []

        for rank, index in enumerate(
            order,
            start=1
        ):
            result = results[index].copy()

            result["hybrid_rank"] = (
                result["rank"]
            )

            result["rank"] = rank

            result["rerank_score"] = float(
                scores[index]
            )

            result["score"] = float(
                scores[index]
            )

            reranked.append(result)

        return reranked