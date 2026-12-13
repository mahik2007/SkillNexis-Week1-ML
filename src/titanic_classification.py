"""Week 2: Titanic survival classification and model comparison."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "titanic.csv"
OUTPUT_DIR = ROOT / "outputs" / "week2"
FIGURE_DIR = OUTPUT_DIR / "figures"

FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, None]


def make_one_hot_encoder():
    """Support scikit-learn versions before and after sparse_output."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", make_one_hot_encoder()),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def load_titanic(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Titanic dataset not found at {path}. "
            "Add the Week 1 titanic.csv file to data/raw/."
        )
    data = pd.read_csv(path)
    required = set(FEATURES + ["survived"])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Titanic dataset is missing columns: {sorted(missing)}")
    return data[FEATURES + ["survived"]].copy()


def build_model(estimator) -> Pipeline:
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", estimator),
    ])


def train_and_evaluate(data: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> dict:
    """Train classification models; tune tree depth using training CV only."""
    missing_target = data["survived"].isna().sum()
    if missing_target:
        data = data.dropna(subset=["survived"]).copy()
    X = data[FEATURES].copy()
    y = data["survived"].astype(int)
    if y.nunique() != 2:
        raise ValueError("The survived target must contain exactly two classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": build_model(
            LogisticRegression(max_iter=1500, solver="lbfgs")
        ),
        "Decision Tree (default)": build_model(
            DecisionTreeClassifier(random_state=42)
        ),
        "K-Nearest Neighbors": build_model(
            KNeighborsClassifier(n_neighbors=5)
        ),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        fitted[name] = model
        results[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        }

    # Select max_depth by cross-validation on training data, not test accuracy.
    depth_scores = []
    for depth in DEPTHS:
        candidate = build_model(
            DecisionTreeClassifier(max_depth=depth, random_state=42)
        )
        scores = cross_val_score(candidate, X_train, y_train, cv=5, scoring="accuracy")
        depth_scores.append({
            "max_depth": "None" if depth is None else depth,
            "mean_cv_accuracy": float(scores.mean()),
            "std_cv_accuracy": float(scores.std()),
        })

    best_depth_row = max(depth_scores, key=lambda row: row["mean_cv_accuracy"])
    best_depth = None if best_depth_row["max_depth"] == "None" else best_depth_row["max_depth"]
    tuned_tree = build_model(
        DecisionTreeClassifier(max_depth=best_depth, random_state=42)
    )
    tuned_tree.fit(X_train, y_train)
    tuned_predictions = tuned_tree.predict(X_test)
    results["Decision Tree (tuned)"] = {
        "accuracy": float(accuracy_score(y_test, tuned_predictions)),
        "precision": float(precision_score(y_test, tuned_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, tuned_predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, tuned_predictions, zero_division=0)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    logistic_predictions = fitted["Logistic Regression"].predict(X_test)
    cm = confusion_matrix(y_test, logistic_predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Did not survive", "Survived"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Titanic · Logistic Regression")
    fig.tight_layout()
    fig.savefig(figure_dir / "logistic_confusion_matrix.png", dpi=160)
    plt.close(fig)

    comparison = pd.DataFrame(results).T.sort_values("accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    comparison["accuracy"].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Titanic model accuracy comparison")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figure_dir / "model_accuracy_comparison.png", dpi=160)
    plt.close(fig)

    depth_labels = [str(row["max_depth"]) for row in depth_scores]
    depth_values = [row["mean_cv_accuracy"] for row in depth_scores]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(depth_labels, depth_values, marker="o")
    ax.set_xlabel("Decision Tree max_depth")
    ax.set_ylabel("Mean 5-fold CV accuracy")
    ax.set_title("Decision Tree depth tuning (training data only)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "decision_tree_depth_tuning.png", dpi=160)
    plt.close(fig)

    report = {
        "dataset_rows": int(len(data)),
        "features": FEATURES,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "logistic_regression_confusion_matrix": cm.tolist(),
        "models": results,
        "decision_tree_depth_cv": depth_scores,
        "selected_max_depth": best_depth,
        "selected_depth_cv_accuracy": best_depth_row["mean_cv_accuracy"],
        "logistic_regression_classification_report": classification_report(
            y_test, logistic_predictions, output_dict=True, zero_division=0
        ),
        "note": "Preprocessing is fitted inside each pipeline on training folds only.",
    }
    (output_dir / "classification_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(results).T.to_csv(output_dir / "model_comparison.csv", index=True)
    return report


def main():
    data = load_titanic()
    print("Titanic Week 2 classification")
    print(f"Rows: {len(data)}")
    print("\nMissing values:")
    print(data.isna().sum().to_string())
    report = train_and_evaluate(data)
    print("\nModel test accuracy:")
    for name, metrics in report["models"].items():
        print(f"  {name}: {metrics['accuracy']:.3f}")
    print(f"\nBest Decision Tree max_depth: {report['selected_max_depth']}")
    print(f"Results saved in: {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
