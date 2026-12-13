import numpy as np
import pandas as pd

from src.house_price_prediction import train_and_evaluate


def test_house_price_regression_pipeline_on_sample_data(tmp_path):
    rng = np.random.default_rng(7)
    area = np.linspace(500, 2500, 60)
    data = pd.DataFrame({
        "Id": np.arange(1, 61),
        "GrLivArea": area,
        "OverallQual": rng.integers(3, 10, size=60),
        "Neighborhood": ["A" if i % 2 else "B" for i in range(60)],
        "SalePrice": 30000 + area * 100 + rng.normal(0, 5000, size=60),
    })
    metrics = train_and_evaluate(data, tmp_path)
    assert metrics["model"] == "LinearRegression"
    assert metrics["train_rows"] == 48
    assert metrics["test_rows"] == 12
    assert np.isfinite(metrics["r2_score"])
    assert (tmp_path / "actual_vs_predicted.png").exists()
    assert (tmp_path / "actual_vs_predicted.svg").exists()
    assert (tmp_path / "residuals.svg").exists()
    assert (tmp_path / "regression_metrics.json").exists()
