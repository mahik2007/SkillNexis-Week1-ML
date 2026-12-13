"""SVM evaluation practice: cross-validation, GridSearchCV and joblib."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import dump, load
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "week4" / "svm_optimization"

def run_svm_optimization(output_dir: str | Path = OUTPUT_DIR) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_wine()
    X, y = dataset.data, dataset.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_pipeline = Pipeline([("scaler", StandardScaler()), ("svc", SVC())])

    # Practice Q1: cross_val_score estimates baseline accuracy on training data.
    cv_scores = cross_val_score(base_pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    # Practice Q2: tune SVM hyperparameters using training data only.
    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__kernel": ["linear", "rbf"],
        "svc__gamma": ["scale", "auto"],
    }
    search = GridSearchCV(base_pipeline, param_grid, cv=cv, scoring="accuracy",
                          n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, predictions))

    # Practice Q3: persist the complete preprocessing + SVM pipeline.
    model_path = output_dir / "best_wine_svm.joblib"
    dump(best_model, model_path)

    # Practice Q4: reload and predict on a held-out row.
    loaded_model = load(model_path)
    reloaded_prediction = int(loaded_model.predict(X_test[:1])[0])
    reload_verified = bool(reloaded_prediction == int(predictions[0]))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_estimator(
        best_model, X_test, y_test, display_labels=dataset.target_names,
        cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title("Optimized SVM — Wine Test Set")
    fig.tight_layout()
    fig.savefig(output_dir / "svm_confusion_matrix.svg", bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "dataset": "scikit-learn Wine recognition dataset",
        "samples": int(len(y)),
        "features": int(X.shape[1]),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "baseline_cross_val_accuracy_mean": float(cv_scores.mean()),
        "baseline_cross_val_accuracy_std": float(cv_scores.std()),
        "best_parameters": search.best_params_,
        "best_grid_search_cv_accuracy": float(search.best_score_),
        "held_out_test_accuracy": test_accuracy,
        "model_save_load_prediction_verified": reload_verified,
        "classes": dataset.target_names.tolist(),
    }
    (output_dir / "svm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "model_report.md").write_text(
        "# SVM Optimization — Practice Set Results\n\n"
        f"- Dataset: scikit-learn Wine ({len(y)} samples, {X.shape[1]} features)\n"
        f"- Baseline 5-fold CV accuracy: **{cv_scores.mean():.4f} ± {cv_scores.std():.4f}**\n"
        f"- Best GridSearchCV accuracy: **{search.best_score_:.4f}**\n"
        f"- Held-out test accuracy: **{test_accuracy:.4f}**\n"
        f"- Best parameters: `{search.best_params_}`\n"
        f"- Save/reload prediction verified: **{reload_verified}**\n\n"
        "A stratified 80/20 split is used. Cross-validation and GridSearchCV operate only on the training partition; the test partition is reserved for final evaluation. The scaler is inside the Pipeline to prevent preprocessing leakage.\n",
        encoding="utf-8"
    )
    return metrics

if __name__ == "__main__":
    result = run_svm_optimization()
    print(json.dumps(result, indent=2))
