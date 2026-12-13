from pathlib import Path
import pandas as pd
from src.customer_segmentation import run_segmentation, load_customer_data

ROOT = Path(__file__).resolve().parents[1]

def test_customer_segmentation_outputs(tmp_path):
    result = run_segmentation(ROOT / "data/raw/Mall_Customers.csv", tmp_path)
    assert result["rows_after_cleaning"] == 200
    assert result["clusters"] == 5
    assert result["model_save_load_verified"] is True
    assert (tmp_path / "customer_segments.csv").exists()
    assert (tmp_path / "cluster_profiles.csv").exists()
    assert (tmp_path / "segmentation_metrics.json").exists()
    assert (tmp_path / "figures/income_spending_clusters.svg").exists()

def test_spending_tiers_are_assignment_labels():
    df = load_customer_data(ROOT / "data/raw/Mall_Customers.csv")
    assert len(df) == 200
    assert df["Spending Score (1-100)"].between(1, 100).all()
