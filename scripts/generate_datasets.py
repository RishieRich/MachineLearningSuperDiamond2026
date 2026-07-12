"""Generate deterministic, educational CSV datasets used by the notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_blobs, make_classification

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEED = 42


def build_housing(rng: np.random.Generator) -> pd.DataFrame:
    rows = 600
    area = rng.normal(1_750, 480, rows).clip(550, 3_600)
    bedrooms = rng.integers(1, 6, rows)
    age = rng.integers(0, 51, rows)
    distance = rng.gamma(2.2, 2.3, rows).clip(0.2, 20)
    neighbourhood = rng.choice(["central", "suburban", "outskirts"], rows, p=[0.3, 0.5, 0.2])
    neighbourhood_value = pd.Series(neighbourhood).map(
        {"central": 95_000, "suburban": 35_000, "outskirts": 0}
    ).to_numpy()
    price = (
        65_000
        + area * 185
        + bedrooms * 14_000
        - age * 1_750
        - distance * 4_200
        + neighbourhood_value
        + rng.normal(0, 28_000, rows)
    )
    return pd.DataFrame(
        {
            "area_sqft": area.round(1),
            "bedrooms": bedrooms,
            "age_years": age,
            "distance_km": distance.round(2),
            "neighbourhood": neighbourhood,
            "price": price.round(2),
        }
    )


def build_churn() -> pd.DataFrame:
    features, target = make_classification(
        n_samples=900,
        n_features=5,
        n_informative=4,
        n_redundant=1,
        weights=[0.68, 0.32],
        class_sep=1.05,
        random_state=SEED,
    )
    frame = pd.DataFrame(
        features,
        columns=["tenure_signal", "usage_signal", "support_signal", "value_signal", "risk_signal"],
    )
    frame["monthly_spend"] = (55 + frame.pop("value_signal") * 14).clip(10, 140).round(2)
    frame["support_calls"] = (3 + frame.pop("support_signal") * 1.5).clip(0, 10).round().astype(int)
    frame["tenure_months"] = (30 + frame.pop("tenure_signal") * 12).clip(1, 72).round().astype(int)
    frame["weekly_usage_hours"] = (12 + frame.pop("usage_signal") * 4).clip(0.5, 30).round(1)
    frame["risk_score"] = frame["risk_signal"].round(3)
    frame["contract"] = np.where(frame["tenure_months"] > 36, "annual", "monthly")
    frame["region"] = np.select(
        [frame["risk_score"] < -0.5, frame["risk_score"] > 0.7],
        ["north", "south"],
        default="west",
    )
    frame["churned"] = target
    return frame


def build_iris() -> pd.DataFrame:
    dataset = load_iris(as_frame=True)
    frame = dataset.frame.rename(
        columns={
            "sepal length (cm)": "sepal_length_cm",
            "sepal width (cm)": "sepal_width_cm",
            "petal length (cm)": "petal_length_cm",
            "petal width (cm)": "petal_width_cm",
        }
    )
    frame["species"] = frame.pop("target").map(dict(enumerate(dataset.target_names)))
    return frame


def build_segments() -> pd.DataFrame:
    values, _ = make_blobs(
        n_samples=450,
        centers=[(28, 35, 18), (52, 78, 52), (38, 48, 82), (65, 92, 28)],
        cluster_std=[5.0, 7.0, 6.0, 5.5],
        random_state=SEED,
    )
    frame = pd.DataFrame(values, columns=["age", "annual_income_k", "spending_score"])
    frame["age"] = frame["age"].clip(18, 80).round().astype(int)
    frame["annual_income_k"] = frame["annual_income_k"].clip(15, 130).round(1)
    frame["spending_score"] = frame["spending_score"].clip(1, 100).round(1)
    return frame.sample(frac=1, random_state=SEED).reset_index(drop=True)


def build_sales(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2015-01-01", periods=132, freq="MS")
    month = np.arange(len(dates))
    trend = 220 + month * 2.4
    seasonality = 38 * np.sin(2 * np.pi * month / 12) + 15 * np.cos(2 * np.pi * month / 6)
    promotion = (rng.random(len(dates)) < 0.16).astype(int)
    sales = trend + seasonality + promotion * 30 + rng.normal(0, 10, len(dates))
    return pd.DataFrame({"month": dates, "promotion": promotion, "sales": sales.round(2)})


def build_baskets(rng: np.random.Generator) -> pd.DataFrame:
    items = ["bread", "butter", "milk", "eggs", "coffee", "tea", "sugar", "cereal"]
    records = []
    for transaction_id in range(1, 501):
        basket = set()
        if rng.random() < 0.55:
            basket.add("bread")
            if rng.random() < 0.68:
                basket.add("butter")
        if rng.random() < 0.58:
            basket.add("milk")
            if rng.random() < 0.60:
                basket.add("cereal")
        if rng.random() < 0.36:
            basket.add("coffee")
            if rng.random() < 0.74:
                basket.add("sugar")
        if rng.random() < 0.29:
            basket.add("tea")
            if rng.random() < 0.55:
                basket.add("sugar")
        if rng.random() < 0.35:
            basket.add("eggs")
        if not basket:
            basket.add(rng.choice(items))
        records.append({"transaction_id": transaction_id, **{item: int(item in basket) for item in items}})
    return pd.DataFrame(records)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    datasets = {
        "housing.csv": build_housing(rng),
        "customer_churn.csv": build_churn(),
        "iris.csv": build_iris(),
        "customer_segments.csv": build_segments(),
        "monthly_sales.csv": build_sales(rng),
        "market_basket.csv": build_baskets(rng),
    }
    for filename, frame in datasets.items():
        frame.to_csv(DATA_DIR / filename, index=False)
        print(f"Wrote {filename}: {frame.shape[0]} rows x {frame.shape[1]} columns")


if __name__ == "__main__":
    main()
