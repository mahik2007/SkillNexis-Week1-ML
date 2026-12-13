from src.svm_model_optimization import run_svm_optimization

def test_svm_cross_validation_grid_search_and_persistence(tmp_path):
    result = run_svm_optimization(tmp_path)
    assert 0 <= result["baseline_cross_val_accuracy_mean"] <= 1
    assert 0 <= result["best_grid_search_cv_accuracy"] <= 1
    assert 0 <= result["held_out_test_accuracy"] <= 1
    assert result["model_save_load_prediction_verified"] is True
    assert (tmp_path / "best_wine_svm.joblib").exists()
    assert (tmp_path / "svm_metrics.json").exists()
