
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json

from dataclasses import asdict
from functools import lru_cache
from threading import Lock
from time import perf_counter
from typing import Literal

import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from config import REPORTS_DIR
from build_documents import load_documents
from tfidf_search import TfidfSearch
from hybrid_search import HybridSearch
from llm_client import OllamaClient
from rag_pipeline import RAGPipeline

from query_filters import (
    SearchFilters,
    resolve_filters,
    get_eligible_indices,
    rank_positions
)


app = FastAPI(
    title="Real Estate Semantic Search API",
    description=(
        "Многоязычный поиск недвижимости "
        "и генерация рекомендаций с использованием RAG."
    ),
    version="1.0.0"
)

model_lock = Lock()

search_engine = None

tfidf_engine = None

llm_client = None


class FilterRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False
    )

    min_price: float | None = Field(
        default=None,
        ge=0
    )

    max_price: float | None = Field(
        default=None,
        ge=0
    )

    bedrooms: int | None = Field(
        default=None,
        ge=0
    )

    min_bathrooms: float | None = Field(
        default=None,
        ge=0
    )

    min_area: float | None = Field(
        default=None,
        ge=0
    )

    city: str | None = None

    state: str | None = None

    amenities: list[str] = Field(
        default_factory=list,
        max_length=27
    )

    pets: list[str] = Field(
        default_factory=list,
        max_length=10
    )

    def to_filters(self):
        data = self.model_dump()

        data["amenities"] = tuple(
            data["amenities"]
        )

        data["pets"] = tuple(
            data["pets"]
        )

        return SearchFilters(**data)


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    filters: FilterRequest = Field(
        default_factory=FilterRequest
    )

    auto_filters: bool = True


class SearchRequest(QueryRequest):
    mode: Literal[
        "tfidf",
        "bm25",
        "semantic",
        "hybrid",
        "rerank"
    ] = "rerank"

    top_k: int = Field(
        default=10,
        ge=1,
        le=50
    )


class RAGRequest(QueryRequest):
    rerank: bool = True

    language: Literal[
        "ru",
        "en"
    ] | None = None


def get_search_engine():
    global search_engine

    if search_engine is None:
        search_engine = HybridSearch.load(
            device="cpu",
            reranker_device="cpu"
        )

    return search_engine


def get_tfidf_engine():
    global tfidf_engine

    if tfidf_engine is None:
        tfidf_engine = TfidfSearch.load()

    return tfidf_engine


def get_llm_client():
    global llm_client

    if llm_client is None:
        llm_client = OllamaClient()

    return llm_client


@lru_cache(maxsize=1)
def get_filter_options():
    documents = load_documents()

    cities = set()
    states = set()
    amenities = set()
    pets = set()

    for document in documents:
        metadata = document["metadata"]

        if metadata["city"]:
            cities.add(metadata["city"])

        if metadata["state"]:
            states.add(metadata["state"])

        amenities.update(
            metadata["amenities"]
        )

        pets.update(
            metadata["pets_allowed"]
        )

    return {
        "documents_count": len(documents),
        "cities": sorted(cities),
        "states": sorted(states),
        "amenities": sorted(amenities),
        "pets": sorted(pets)
    }


def search_single_algorithm(
    engine,
    query,
    filters,
    top_k,
    positive_only=False
):
    eligible_indices = get_eligible_indices(
        engine.documents,
        filters
    )

    if len(eligible_indices) == 0:
        return []

    scores = engine.get_scores(query)

    indices = rank_positions(
        scores,
        eligible_indices,
        top_k,
        positive_only=positive_only
    )

    results = []

    for rank, index in enumerate(
        indices,
        start=1
    ):
        document = engine.documents[index]

        results.append({
            "rank": rank,
            "id": document["id"],
            "score": float(scores[index]),
            "text": document["text"],
            "metadata": document["metadata"]
        })

    return results


@app.get("/")
def root():
    return {
        "name": "Real Estate Semantic Search",
        "version": "1.0.0",
        "documentation": "/docs",
        "historical_data": True
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "search_engine_loaded": (
            search_engine is not None
        ),
        "tfidf_loaded": (
            tfidf_engine is not None
        ),
        "reranker_loaded": (
            search_engine is not None
            and search_engine.reranker is not None
        ),
        "llm_client_initialized": (
            llm_client is not None
        )
    }


@app.get("/options")
def options():
    try:
        return get_filter_options()

    except (
        FileNotFoundError,
        ValueError
    ) as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error


@app.get("/metrics")
def metrics():
    evaluation_path = (
        REPORTS_DIR
        / "evaluation"
        / "test_summary.csv"
    )

    rag_path = (
        REPORTS_DIR
        / "rag"
        / "rag_summary.json"
    )

    search_metrics = []

    rag_metrics = None

    if evaluation_path.exists():
        df = pd.read_csv(
            evaluation_path
        )

        search_metrics = json.loads(
            df.to_json(
                orient="records"
            )
        )

    if rag_path.exists():
        with open(
            rag_path,
            encoding="utf-8"
        ) as file:
            rag_metrics = json.load(file)

    return {
        "search_metrics": search_metrics,
        "rag_metrics": rag_metrics
    }


@app.post("/search")
def search(request: SearchRequest):
    try:
        filters = resolve_filters(
            request.query,
            explicit=request.filters.to_filters(),
            auto_filters=request.auto_filters
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    try:
        with model_lock:
            if request.mode == "tfidf":
                engine = get_tfidf_engine()
            else:
                engine = get_search_engine()

            start_time = perf_counter()

            if request.mode == "tfidf":
                results = search_single_algorithm(
                    engine,
                    request.query,
                    filters,
                    request.top_k,
                    positive_only=True
                )

            elif request.mode == "bm25":
                results = search_single_algorithm(
                    engine.bm25,
                    request.query,
                    filters,
                    request.top_k,
                    positive_only=True
                )

            elif request.mode == "semantic":
                results = search_single_algorithm(
                    engine.semantic,
                    request.query,
                    filters,
                    request.top_k
                )

            else:
                results = engine.search(
                    query=request.query,
                    top_k=request.top_k,
                    filters=filters,
                    candidate_k=20,
                    rerank=request.mode == "rerank",
                    rerank_k=20,
                    auto_filters=False
                )

            latency_ms = (
                perf_counter() - start_time
            ) * 1000

        return {
            "query": request.query,
            "mode": request.mode,
            "filters": asdict(filters),
            "count": len(results),
            "latency_ms": latency_ms,
            "historical_data": True,
            "results": results
        }

    except (
        FileNotFoundError,
        RuntimeError,
        ValueError
    ) as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error


@app.post("/rag")
def rag(request: RAGRequest):
    try:
        filters = resolve_filters(
            request.query,
            explicit=request.filters.to_filters(),
            auto_filters=request.auto_filters
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    try:
        with model_lock:
            pipeline = RAGPipeline(
                search_engine=get_search_engine(),
                llm=get_llm_client(),
                rerank=request.rerank
            )

            result = pipeline.answer(
                query=request.query,
                filters=filters,
                auto_filters=False,
                language=request.language
            )

        return result

    except (
        FileNotFoundError,
        RuntimeError,
        ValueError
    ) as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error
