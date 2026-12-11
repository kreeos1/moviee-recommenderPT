
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

RATING_VALUES = np.arange(0.5, 5.5, 0.5)


def load_rating_data(file_path):
    data = pd.read_csv(file_path)

    if "rating" not in data.columns:
        raise ValueError("Dataset must contain a rating column.")

    ratings = pd.to_numeric(data["rating"], errors="coerce")
    ratings = ratings.dropna()

    ratings = ratings[
        ratings.between(0.5, 5.0)
    ]

    if ratings.empty:
        raise ValueError("No valid ratings found in the dataset.")

    return ratings


def calculate_psi(reference, current):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference / reference.sum()
    current = current / current.sum()

    epsilon = 0.000001

    reference = np.clip(reference, epsilon, None)
    current = np.clip(current, epsilon, None)

    psi = np.sum(
        (current - reference)
        * np.log(current / reference)
    )

    return float(psi)


def monitor_rating_drift(
    reference_path=None,
    current_path=None
):
    if reference_path is None:
        reference_path = DATA_DIR / "train_ratings.csv"

    if current_path is None:
        current_path = DATA_DIR / "test_ratings.csv"

    reference = load_rating_data(reference_path)
    current = load_rating_data(current_path)

    reference_distribution = (
        reference.value_counts()
        .reindex(RATING_VALUES, fill_value=0)
        .values
    )

    current_distribution = (
        current.value_counts()
        .reindex(RATING_VALUES, fill_value=0)
        .values
    )

    psi = calculate_psi(
        reference_distribution,
        current_distribution
    )

    if psi < 0.10:
        status = "Stable"
    elif psi < 0.20:
        status = "Moderate Drift"
    else:
        status = "Significant Drift"

    return {
        "status": status,
        "psi": round(psi, 4),
        "reference_count": len(reference),
        "current_count": len(current),
        "reference_mean": round(float(reference.mean()), 3),
        "current_mean": round(float(current.mean()), 3),
        "reference_std": round(float(reference.std()), 3),
        "current_std": round(float(current.std()), 3),
        "distribution": pd.DataFrame({
            "Rating": RATING_VALUES,
            "Training": reference_distribution,
            "Comparison": current_distribution
        })
    }
