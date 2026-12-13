"""Week 2 mini-project: Kaggle Ames House Prices with Linear Regression."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "raw" / "house_prices" / "train.csv"
OUTPUT_DIR = ROOT / "outputs" / "week2" / "house_prices"


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def load_housing_data(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Download train.csv from Kaggle's "
            "'House Prices - Advanced Regression Techniques' competition and "
            "save it as data/raw/house_prices/train.csv. See README.md."
        )
    data = pd.read_csv(path)
    if "SalePrice" not in data.columns:
        raise ValueError("The Kaggle training file must contain the SalePrice target.")
    return data


def build_regression_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", make_one_hot_encoder()),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])


def train_and_evaluate(data: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> dict:
    """Train/evaluate a leakage-safe Linear Regression pipeline."""
    data = data.dropna(subset=["SalePrice"]).copy()
    y = pd.to_numeric(data["SalePrice"], errors="coerce")
    valid = y.notna()
    data, y = data.loc[valid].copy(), y.loc[valid]
    X = data.drop(columns=["SalePrice"])
    if "Id" in X.columns:
        X = X.drop(columns=["Id"])
    if X.empty:
        raise ValueError("No predictor columns remain after removing SalePrice and Id.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = build_regression_pipeline(X_train)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "dataset_rows": int(len(data)),
        "feature_count": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "r2_score": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "model": "LinearRegression",
        "split": "80% train / 20% test; random_state=42",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predictions, alpha=0.65)
    lower = min(float(y_test.min()), float(predictions.min()))
    upper = max(float(y_test.max()), float(predictions.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--")
    ax.set_xlabel("Actual SalePrice")
    ax.set_ylabel("Predicted SalePrice")
    ax.set_title("Kaggle House Prices · Actual vs Predicted")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=160)
    fig.savefig(output_dir / "actual_vs_predicted.svg", format="svg")
    plt.close(fig)

    residuals = y_test - predictions
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(predictions, residuals, alpha=0.65)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted SalePrice")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("House Price Prediction · Residuals")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=160)
    fig.savefig(output_dir / "residuals.svg", format="svg")
    plt.close(fig)

    (output_dir / "regression_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame({
        "actual_sale_price": y_test.to_numpy(),
        "predicted_sale_price": predictions,
    }).to_csv(output_dir / "test_predictions.csv", index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,
                        help="Path to Kaggle train.csv")
    args = parser.parse_args()
    data = load_housing_data(args.data)
    print("Kaggle House Prices · Linear Regression")
    print(f"Dataset shape: {data.shape}")
    print("\nMissing values (top 15):")
    print(data.isna().sum().sort_values(ascending=False).head(15).to_string())
    metrics = train_and_evaluate(data)
    print("\nEvaluation:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"\nOutputs saved in: {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
