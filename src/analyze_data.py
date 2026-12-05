
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import RAW_DATA_PATH, REPORTS_DIR


def load_data():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Датасет не найден. "
            "Запустите python src/download_data.py"
        )

    return pd.read_csv(
        RAW_DATA_PATH,
        low_memory=False
    )


def analyze_missing_values(df):
    result = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().to_numpy(),
        "dtype": df.dtypes.astype(str).to_numpy(),
        "unique_count": df.nunique().to_numpy()
    })

    result["missing_percent"] = (
        result["missing_count"] / len(df) * 100
    )

    return result.sort_values(
        "missing_percent",
        ascending=False
    ).reset_index(drop=True)


def analyze_numeric_features(df):
    columns = [
        "price",
        "square_feet",
        "bedrooms",
        "bathrooms",
        "latitude",
        "longitude"
    ]

    numeric = df[columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    result = numeric.describe().T

    result["median"] = numeric.median()
    result["missing_count"] = numeric.isna().sum()
    result["zero_count"] = numeric.eq(0).sum()
    result["negative_count"] = numeric.lt(0).sum()

    result.index.name = "feature"

    return result


def analyze_text_features(df):
    results = []

    for column in ["title", "body"]:
        texts = df[column].fillna("").astype(str)

        char_counts = texts.str.len()
        word_counts = texts.str.split().str.len()

        results.append({
            "column": column,
            "empty_count": int(
                texts.str.strip().eq("").sum()
            ),
            "min_chars": int(char_counts.min()),
            "max_chars": int(char_counts.max()),
            "mean_chars": float(char_counts.mean()),
            "median_chars": float(char_counts.median()),
            "min_words": int(word_counts.min()),
            "max_words": int(word_counts.max()),
            "mean_words": float(word_counts.mean()),
            "median_words": float(word_counts.median()),
            "p95_words": float(word_counts.quantile(0.95))
        })

    return pd.DataFrame(results)


def analyze_categories(df, column):
    counts = (
        df[column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .rename_axis(column)
        .reset_index(name="count")
    )

    counts["percent"] = (
        counts["count"] / len(df) * 100
    )

    return counts


def analyze_amenities(df):
    counter = Counter()

    for value in df["amenities"].dropna():
        amenities = {
            item.strip().lower()
            for item in str(value).split(",")
            if item.strip()
            and item.strip().lower() not in {
                "none", "nan", "unknown"
            }
        }

        counter.update(amenities)

    result = pd.DataFrame(
        counter.most_common(),
        columns=["amenity", "count"]
    )

    result["percent"] = (
        result["count"] / len(df) * 100
    )

    return result


def analyze_duplicates(df):
    normalized_titles = (
        df["title"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    normalized_bodies = (
        df["body"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    valid_bodies = normalized_bodies[
        normalized_bodies.ne("")
    ]

    text_pairs = pd.DataFrame({
        "title": normalized_titles,
        "body": normalized_bodies
    })

    text_pairs = text_pairs.loc[
        text_pairs["body"].ne("")
    ]

    return {
        "duplicate_rows": int(
            df.duplicated().sum()
        ),
        "duplicate_ids": int(
            df["id"].duplicated().sum()
        ),
        "duplicate_bodies": int(
            valid_bodies.duplicated().sum()
        ),
        "duplicate_title_body_pairs": int(
            text_pairs.duplicated().sum()
        )
    }


def save_plot(fig, path):
    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_bar_plot(
    data,
    label_column,
    title,
    xlabel,
    path,
    limit=15
):
    subset = data.head(limit)

    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        subset[label_column].astype(str),
        subset["count"]
    )

    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)

    save_plot(fig, path)


def create_plots(
    df,
    missing,
    amenities,
    cities,
    states,
    pets,
    figures_path
):
    sns.set_theme(style="whitegrid")

    usd_monthly = df.loc[
        df["currency"].astype(str).str.strip().str.upper().eq("USD")
        & df["price_type"].astype(str).str.strip().str.lower().eq("monthly")
    ]

    prices = pd.to_numeric(
        usd_monthly["price"],
        errors="coerce"
    )

    prices = prices[
        np.isfinite(prices) & prices.gt(0)
    ]

    if not prices.empty:
        price_limit = prices.quantile(0.99)

        fig, ax = plt.subplots(figsize=(11, 6))

        sns.histplot(
            prices[prices.le(price_limit)],
            bins=50,
            kde=True,
            ax=ax
        )

        ax.set_title(
            "Распределение месячной стоимости аренды"
        )

        ax.set_xlabel("Стоимость аренды, USD")
        ax.set_ylabel("Количество объявлений")

        save_plot(
            fig,
            figures_path / "price_distribution.png"
        )

    sizes = pd.to_numeric(
        df["square_feet"],
        errors="coerce"
    )

    sizes = sizes[
        np.isfinite(sizes) & sizes.gt(0)
    ]

    if not sizes.empty:
        fig, ax = plt.subplots(figsize=(11, 6))

        sns.histplot(
            sizes[sizes.le(sizes.quantile(0.99))],
            bins=50,
            kde=True,
            ax=ax
        )

        ax.set_title("Распределение площади квартир")
        ax.set_xlabel("Площадь, квадратные футы")
        ax.set_ylabel("Количество объявлений")

        save_plot(
            fig,
            figures_path / "area_distribution.png"
        )

    fig, ax = plt.subplots(figsize=(11, 8))

    missing_plot = missing.loc[
        missing["missing_count"].gt(0)
    ]

    ax.barh(
        missing_plot["column"],
        missing_plot["missing_percent"]
    )

    ax.invert_yaxis()
    ax.set_title("Пропущенные значения")
    ax.set_xlabel("Доля пропусков, %")

    save_plot(
        fig,
        figures_path / "missing_values.png"
    )

    create_bar_plot(
        cities,
        "cityname",
        "Города с наибольшим количеством объявлений",
        "Количество объявлений",
        figures_path / "top_cities.png"
    )

    create_bar_plot(
        states,
        "state",
        "Штаты с наибольшим количеством объявлений",
        "Количество объявлений",
        figures_path / "top_states.png"
    )

    create_bar_plot(
        amenities,
        "amenity",
        "Наиболее распространённые удобства",
        "Количество объявлений",
        figures_path / "top_amenities.png"
    )

    create_bar_plot(
        pets,
        "pets_allowed",
        "Условия проживания с животными",
        "Количество объявлений",
        figures_path / "pets_allowed.png"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    body_lengths = (
        df["body"]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    sns.histplot(
        body_lengths,
        bins=50,
        ax=ax
    )

    ax.set_title("Распределение длины описаний")
    ax.set_xlabel("Количество слов")
    ax.set_ylabel("Количество объявлений")

    save_plot(
        fig,
        figures_path / "text_length_distribution.png"
    )

    numeric = df[
        ["price", "square_feet", "bedrooms", "bathrooms"]
    ].apply(pd.to_numeric, errors="coerce")

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        numeric.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax
    )

    ax.set_title("Корреляции числовых признаков")

    save_plot(
        fig,
        figures_path / "correlation_matrix.png"
    )


def analyze_data():
    df = load_data()

    reports_path = REPORTS_DIR / "eda"
    figures_path = REPORTS_DIR / "figures"

    reports_path.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_path.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Начат исследовательский анализ данных.")
    print(f"Количество объявлений: {len(df)}")
    print(f"Количество столбцов: {len(df.columns)}")

    missing = analyze_missing_values(df)
    numeric = analyze_numeric_features(df)
    text = analyze_text_features(df)
    amenities = analyze_amenities(df)
    duplicates = analyze_duplicates(df)

    category_columns = [
        "cityname",
        "state",
        "pets_allowed",
        "category",
        "currency",
        "price_type",
        "fee",
        "has_photo",
        "source"
    ]

    categories = {
        column: analyze_categories(df, column)
        for column in category_columns
    }

    missing.to_csv(
        reports_path / "missing_values.csv",
        index=False
    )

    numeric.to_csv(
        reports_path / "numeric_statistics.csv"
    )

    text.to_csv(
        reports_path / "text_statistics.csv",
        index=False
    )

    amenities.to_csv(
        reports_path / "amenities_distribution.csv",
        index=False
    )

    for column, result in categories.items():
        result.to_csv(
            reports_path / f"{column}_distribution.csv",
            index=False
        )

    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "unique_ids": int(df["id"].nunique()),
        "unique_cities": int(df["cityname"].nunique()),
        "unique_states": int(df["state"].nunique()),
        "unique_amenities": len(amenities),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_cells_percent": float(
            df.isna().sum().sum() / df.size * 100
        ),
        "duplicates": duplicates,
        "text_statistics": text.to_dict(
            orient="records"
        )
    }

    with open(
        reports_path / "eda_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nПропущенные значения:")

    print(
        missing[
            [
                "column",
                "missing_count",
                "missing_percent"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nЧисловые признаки:")
    print(numeric.round(2).to_string())

    print("\nСтатистика текстов:")
    print(text.round(2).to_string(index=False))

    print("\nДубликаты:")

    for name, count in duplicates.items():
        print(f"{name}: {count}")

    print("\nТоп-10 городов:")

    print(
        categories["cityname"]
        .head(10)
        .to_string(index=False)
    )

    print("\nТоп-10 удобств:")

    print(
        amenities
        .head(10)
        .to_string(index=False)
    )

    print("\nВалюты и периоды оплаты:")

    print(
        categories["currency"].to_string(index=False)
    )

    print(
        categories["price_type"].to_string(index=False)
    )

    print("\nПостроение графиков...", flush=True)

    create_plots(
        df,
        missing,
        amenities,
        categories["cityname"],
        categories["state"],
        categories["pets_allowed"],
        figures_path
    )

    print(f"\nОтчёты сохранены: {reports_path}")
    print(f"Графики сохранены: {figures_path}")
    print("Исследовательский анализ завершён.")


if __name__ == "__main__":
    analyze_data()
