import numpy as np
from src.iris_clustering import run_iris_clustering


def test_iris_clustering_generates_required_artifacts(tmp_path):
    result = run_iris_clustering(tmp_path)
    assert result["samples"] == 150
    assert result["features"] == 4
    assert result["n_clusters"] == 3
    assert len(result["pca_explained_variance_ratio"]) == 2
    assert result["model_save_load_verified"] is True
    assert (tmp_path / "clustering_metrics.json").exists()
    assert (tmp_path / "cluster_centers.csv").exists()
    assert (tmp_path / "iris_cluster_assignments.csv").exists()
    assert (tmp_path / "figures/kmeans_pca_clusters.svg").exists()
    assert (tmp_path / "figures/elbow_method.svg").exists()


def test_cluster_centres_have_three_clusters_and_four_features(tmp_path):
    result = run_iris_clustering(tmp_path)
    centers = np.asarray(result["cluster_centers_original_units"])
    assert centers.shape == (3, 4)
