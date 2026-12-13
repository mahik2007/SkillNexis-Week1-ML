import pandas as pd

from src.titanic_classification import train_and_evaluate


def test_titanic_classification_pipeline_returns_metrics(tmp_path):
    # Balanced, deterministic toy data keeps this unit test independent of downloads.
    rows = []
    for i in range(100):
        survived = i % 2
        rows.append({
            "pclass": 1 if survived else 3,
            "sex": "female" if survived else "male",
            "age": 20 + (i % 30),
            "sibsp": i % 2,
            "parch": 0,
            "fare": 60.0 if survived else 8.0,
            "embarked": "C" if survived else "S",
            "survived": survived,
        })
    report = train_and_evaluate(pd.DataFrame(rows), tmp_path)
    assert "Logistic Regression" in report["models"]
    assert "Decision Tree (tuned)" in report["models"]
    assert "K-Nearest Neighbors" in report["models"]
    assert report["test_rows"] == 20
    assert len(report["logistic_regression_confusion_matrix"]) == 2
    assert (tmp_path / "classification_results.json").exists()
    assert (tmp_path / "figures" / "model_accuracy_comparison.png").exists()
