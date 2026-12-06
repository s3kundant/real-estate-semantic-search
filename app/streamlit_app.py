
import os

import pandas as pd
import requests
import streamlit as st


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

REQUEST_TIMEOUT = 360

SEARCH_MODES = {
    "TF-IDF": "tfidf",
    "BM25": "bm25",
    "Семантический поиск": "semantic",
    "Гибридный поиск": "hybrid",
    "Гибридный поиск + Cross-Encoder": "rerank"
}

STATUS_LABELS = {
    "ok": "Рекомендации сформированы",
    "no_candidates": "Нет подходящих объявлений",
    "abstained": "Модель не выбрала рекомендации",
    "invalid_generation": "Ответ не прошёл проверку",
    "partial_validation": "Часть рекомендаций отклонена"
}


st.set_page_config(
    page_title="Real Estate AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


def api_request(
    endpoint,
    method="GET",
    payload=None
):
    try:
        response = requests.request(
            method,
            f"{API_BASE_URL}{endpoint}",
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        if not response.ok:
            try:
                detail = response.json().get(
                    "detail",
                    response.text
                )

            except ValueError:
                detail = response.text

            raise RuntimeError(
                f"Ошибка API {response.status_code}: "
                f"{detail}"
            )

        return response.json()

    except requests.ConnectionError as error:
        raise RuntimeError(
            "Сервер FastAPI недоступен. "
            "Проверьте его запуск."
        ) from error

    except requests.Timeout as error:
        raise RuntimeError(
            "Превышено время ожидания ответа."
        ) from error

    except requests.RequestException as error:
        raise RuntimeError(
            str(error)
        ) from error


@st.cache_data(ttl=300)
def load_options():
    return api_request("/options")


@st.cache_data(ttl=60)
def load_metrics():
    return api_request("/metrics")


def format_value(value, suffix=""):
    if value is None:
        return "Не указано"

    return f"{value}{suffix}"


def render_listing(
    listing,
    position,
    show_score=True
):
    metadata = listing["metadata"]

    title = (
        metadata.get("title")
        or "Без заголовка"
    )

    location = ", ".join(
        value
        for value in [
            metadata.get("city"),
            metadata.get("state")
        ]
        if value
    ) or "Не указано"

    with st.container(border=True):
        st.subheader(
            f"{position}. {title}"
        )

        st.caption(location)

        price = metadata.get("price")

        columns = st.columns(4)

        columns[0].metric(
            "Аренда / месяц",
            (
                f"${price:,.0f}"
                if price is not None
                else "Не указано"
            )
        )

        columns[1].metric(
            "Спален",
            format_value(
                metadata.get("bedrooms")
            )
        )

        columns[2].metric(
            "Ванных",
            format_value(
                metadata.get("bathrooms")
            )
        )

        columns[3].metric(
            "Площадь",
            format_value(
                metadata.get("square_feet"),
                " ft²"
            )
        )

        amenities = ", ".join(
            metadata.get("amenities", [])
        ) or "Не указаны"

        pets = ", ".join(
            metadata.get("pets_allowed", [])
        ) or "Не указано"

        st.write(
            f"Удобства: {amenities}"
        )

        st.write(
            f"Разрешённые животные: {pets}"
        )

        st.caption(
            f"ID объявления: {listing['id']}"
        )

        if (
            show_score
            and "score" in listing
        ):
            st.caption(
                f"Оценка ранжирования: "
                f"{listing['score']:.4f}"
            )

        with st.expander(
            "Описание и дополнительные данные"
        ):
            st.text(
                metadata.get("body")
                or "Описание отсутствует."
            )

            scores = {
                key: value
                for key, value in listing.items()
                if key in {
                    "bm25_score",
                    "semantic_score",
                    "rrf_score",
                    "rerank_score",
                    "hybrid_rank",
                    "retrieval_rank",
                    "retrieval_score"
                }
            }

            if scores:
                st.json(scores)


def render_search_result(result):
    columns = st.columns(3)

    columns[0].metric(
        "Найдено",
        result["count"]
    )

    columns[1].metric(
        "Время поиска",
        f"{result['latency_ms']:.1f} мс"
    )

    columns[2].metric(
        "Алгоритм",
        result["mode"]
    )

    with st.expander(
        "Применённые фильтры"
    ):
        st.json(result["filters"])

    if not result["results"]:
        st.warning(
            "Подходящие объявления не найдены."
        )

        return

    for index, listing in enumerate(
        result["results"],
        start=1
    ):
        render_listing(
            listing,
            index
        )


def render_rag_result(result):
    columns = st.columns(4)

    columns[0].metric(
        "Рекомендаций",
        len(result["recommendations"])
    )

    columns[1].metric(
        "Поиск",
        f"{result['retrieval_ms']:.1f} мс"
    )

    columns[2].metric(
        "Генерация",
        f"{result['generation_ms'] / 1000:.2f} с"
    )

    columns[3].metric(
        "Общее время",
        f"{result['total_ms'] / 1000:.2f} с"
    )

    status = result["status"]

    if status == "ok":
        st.success(
            STATUS_LABELS[status]
        )
    else:
        st.warning(
            STATUS_LABELS.get(
                status,
                status
            )
        )

    st.subheader(
        "Ответ языковой модели"
    )

    st.text(result["answer"])

    st.caption(
        f"Модель: {result['model']} | "
        f"Поиск: {result['retrieval_method']}"
    )

    for index, listing in enumerate(
        result["recommendations"],
        start=1
    ):
        render_listing(
            listing,
            index,
            show_score=False
        )

    with st.expander(
        "Проверка источников и технические данные"
    ):
        st.json({
            "status": result["status"],
            "filters": result["filters"],
            "context_ids": result["context_ids"],
            "validation_errors": (
                result["validation_errors"]
            ),
            "generation_valid": (
                result["generation_valid"]
            ),
            "llm_called": result["llm_called"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": (
                result["completion_tokens"]
            )
        })


def render_metrics():
    st.header(
        "Оценка качества поисковой системы"
    )

    try:
        data = load_metrics()

    except RuntimeError as error:
        st.error(str(error))
        return

    if data["search_metrics"]:
        df = pd.DataFrame(
            data["search_metrics"]
        )

        display_columns = [
            "model",
            "precision_at_10",
            "recall_at_10",
            "hit_rate_at_10",
            "mrr_at_10",
            "ndcg_at_10",
            "mean_latency_ms"
        ]

        display_df = df[
            display_columns
        ].copy()

        display_df.columns = [
            "Модель",
            "Precision@10",
            "Recall@10",
            "Hit Rate@10",
            "MRR@10",
            "NDCG@10",
            "Время, мс"
        ]

        st.dataframe(
            display_df.round(4),
            hide_index=True
        )

        st.subheader(
            "Сравнение NDCG@10"
        )

        st.bar_chart(
            df.set_index("model")[
                "ndcg_at_10"
            ]
        )

        st.subheader(
            "Среднее время поиска, мс"
        )

        st.bar_chart(
            df.set_index("model")[
                "mean_latency_ms"
            ]
        )

        st.caption(
            "Метрики рассчитаны на Test-выборке "
            "из 32 запросов с автоматической "
            "разметкой по метаданным."
        )

    else:
        st.info(
            "Отчёт оценки поиска отсутствует."
        )

    st.header(
        "Оценка RAG"
    )

    rag_metrics = data["rag_metrics"]

    if rag_metrics:
        metric_names = {
            "context_hit_rate": (
                "Релевантность контекста"
            ),
            "answer_hit_rate": (
                "Релевантность рекомендаций"
            ),
            "citation_validity_on_answered": (
                "Корректность источников"
            ),
            "filter_compliance_on_answered": (
                "Соблюдение фильтров"
            )
        }

        columns = st.columns(4)

        for column, (key, label) in zip(
            columns,
            metric_names.items()
        ):
            value = rag_metrics.get(key)

            column.metric(
                label,
                (
                    f"{value:.1%}"
                    if value is not None
                    else "Нет данных"
                )
            )

        with st.expander(
            "Полный отчёт RAG"
        ):
            st.json(rag_metrics)

    else:
        st.info(
            "Отчёт оценки RAG отсутствует."
        )


st.title(
    "🏠 Real Estate AI"
)

st.caption(
    "Многоязычный семантический поиск "
    "недвижимости с использованием RAG"
)

st.info(
    "Используются исторические объявления. "
    "Актуальная доступность недвижимости "
    "не проверяется."
)

try:
    options = load_options()

except RuntimeError as error:
    st.error(str(error))
    st.stop()


st.sidebar.header(
    "Параметры поиска"
)

st.sidebar.metric(
    "Объявлений в каталоге",
    options["documents_count"]
)

with st.sidebar:
    mode = st.radio(
        "Режим работы",
        [
            "Поиск объявлений",
            "Рекомендации ИИ"
        ]
    )

    algorithm = st.selectbox(
        "Поисковый алгоритм",
        list(SEARCH_MODES),
        index=4,
        disabled=(
            mode == "Рекомендации ИИ"
        )
    )

    use_reranker = st.checkbox(
        "Использовать Cross-Encoder в RAG",
        value=True
    )

    top_k = st.slider(
        "Количество результатов поиска",
        min_value=1,
        max_value=20,
        value=5
    )


search_tab, metrics_tab, about_tab = st.tabs(
    [
        "Поиск",
        "Метрики качества",
        "О проекте"
    ]
)

with search_tab:
    with st.form("search_form"):
        query = st.text_area(
            "Что вы ищете?",
            placeholder=(
                "Квартира с бассейном и парковкой "
                "до 1500 долларов"
            ),
            height=110,
            max_chars=2000
        )

        with st.expander(
            "Дополнительные фильтры",
            expanded=True
        ):
            first_row = st.columns(3)

            min_price = first_row[0].number_input(
                "Цена от, USD",
                min_value=0,
                value=None,
                step=100
            )

            max_price = first_row[1].number_input(
                "Цена до, USD",
                min_value=0,
                value=None,
                step=100
            )

            bedrooms = first_row[2].number_input(
                "Количество спален",
                min_value=0,
                value=None,
                step=1
            )

            second_row = st.columns(3)

            state = second_row[0].selectbox(
                "Штат",
                [""]
                + options["states"]
            )

            city = second_row[1].selectbox(
                "Город",
                [""]
                + options["cities"]
            )

            min_area = second_row[2].number_input(
                "Площадь от, ft²",
                min_value=0,
                value=None,
                step=100
            )

            min_bathrooms = st.number_input(
                "Ванных комнат от",
                min_value=0.0,
                value=None,
                step=0.5
            )

            amenities = st.multiselect(
                "Обязательные удобства",
                options["amenities"]
            )

            pets = st.multiselect(
                "Разрешённые животные",
                options["pets"]
            )

            auto_filters = st.checkbox(
                "Извлекать ограничения из запроса",
                value=True
            )

        submitted = st.form_submit_button(
            "Найти недвижимость",
            type="primary"
        )

    if submitted:
        if not query.strip():
            st.warning(
                "Введите поисковый запрос."
            )

        elif (
            min_price is not None
            and max_price is not None
            and min_price > max_price
        ):
            st.error(
                "Минимальная цена превышает максимальную."
            )

        else:
            payload = {
                "query": query.strip(),
                "auto_filters": auto_filters,
                "filters": {
                    "min_price": min_price,
                    "max_price": max_price,
                    "bedrooms": bedrooms,
                    "min_bathrooms": min_bathrooms,
                    "min_area": min_area,
                    "state": state or None,
                    "city": city or None,
                    "amenities": amenities,
                    "pets": pets
                }
            }

            if mode == "Рекомендации ИИ":
                endpoint = "/rag"

                payload["rerank"] = (
                    use_reranker
                )

            else:
                endpoint = "/search"

                payload["mode"] = (
                    SEARCH_MODES[algorithm]
                )

                payload["top_k"] = top_k

            st.session_state.pop(
                "last_result",
                None
            )

            with st.spinner(
                "Обрабатываем запрос..."
            ):
                try:
                    result = api_request(
                        endpoint,
                        method="POST",
                        payload=payload
                    )

                    st.session_state[
                        "last_result"
                    ] = {
                        "endpoint": endpoint,
                        "data": result
                    }

                except RuntimeError as error:
                    st.error(str(error))

    if "last_result" in st.session_state:
        stored = st.session_state[
            "last_result"
        ]

        st.divider()

        st.caption(
            f"Запрос: "
            f"{stored['data']['query']}"
        )

        if stored["endpoint"] == "/search":
            render_search_result(
                stored["data"]
            )
        else:
            render_rag_result(
                stored["data"]
            )


with metrics_tab:
    render_metrics()


with about_tab:
    st.header(
        "Архитектура проекта"
    )

    st.markdown(
        """
        **Поисковые алгоритмы**

        - TF-IDF
        - BM25
        - Multilingual E5
        - FAISS
        - Reciprocal Rank Fusion
        - Cross-Encoder

        **Генерация рекомендаций**

        - Qwen 2.5 3B
        - Ollama
        - RAG
        - Проверка идентификаторов и метаданных

        **Программная архитектура**

        - FastAPI
        - Streamlit
        - REST API
        - Pydantic

        Все основные вычисления выполняются локально.
        """
    )

    st.link_button(
        "Документация REST API",
        f"{API_BASE_URL}/docs"
    )

    st.link_button(
        "Исходный датасет",
        "https://archive.ics.uci.edu/dataset/555/"
        "apartment+for+rent+classified"
    )
