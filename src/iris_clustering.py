"""Week 3: Iris clustering with K-Means, PCA, evaluation, and model persistence."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "week3"
RANDOM_STATE = 42
N_CLUSTERS = 3


def run_iris_clustering(output_dir: str | Path = OUTPUT_DIR) -> dict:
    """Run reproducible Iris clustering and write metrics, plots, and a model."""
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    X = iris.data.copy()
    y_true = iris.target.to_numpy()
    feature_names = list(X.columns)
    target_names = list(iris.target_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Main model: cluster all four standardized features.
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)

    # PCA: reduce four features to two components for plotting and comparison.
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    kmeans_pca = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    pca_cluster_ids = kmeans_pca.fit_predict(X_pca)

    ari_4d = float(adjusted_rand_score(y_true, cluster_ids))
    ari_pca = float(adjusted_rand_score(y_true, pca_cluster_ids))
    silhouette_4d = float(silhouette_score(X_scaled, cluster_ids))
    silhouette_pca = float(silhouette_score(X_pca, pca_cluster_ids))

    elbow = {}
    for k in range(1, 9):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(X_scaled)
        elbow[str(k)] = float(model.inertia_)

    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    pd.DataFrame(centers, columns=feature_names).rename_axis("cluster").to_csv(
        output_dir / "cluster_centers.csv"
    )
    assignments = pd.DataFrame({
        "true_species": [target_names[i] for i in y_true],
        "kmeans_cluster_4d": cluster_ids,
        "kmeans_cluster_pca_2d": pca_cluster_ids,
        "pca_1": X_pca[:, 0],
        "pca_2": X_pca[:, 1],
    })
    assignments.to_csv(output_dir / "iris_cluster_assignments.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    points = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_ids, cmap="viridis",
                        s=58, alpha=.82, edgecolor="white", linewidth=.35)
    projected_centers = pca.transform(kmeans.cluster_centers_)
    ax.scatter(projected_centers[:, 0], projected_centers[:, 1], marker="X",
               s=230, c="red", edgecolor="black", label="Projected centroids")
    ax.set(title="Iris K-Means clusters (4D model projected with PCA)",
           xlabel="Principal Component 1", ylabel="Principal Component 2")
    ax.legend()
    fig.colorbar(points, ax=ax, label="Cluster ID")
    fig.tight_layout()
    fig.savefig(figure_dir / "kmeans_pca_clusters.svg", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for class_id, species in enumerate(target_names):
        mask = y_true == class_id
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=58, alpha=.82, label=species)
    ax.set(title="Iris ground-truth species in PCA space",
           xlabel="Principal Component 1", ylabel="Principal Component 2")
    ax.legend(title="True species")
    fig.tight_layout()
    fig.savefig(figure_dir / "true_species_pca.svg", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ks = [int(k) for k in elbow]
    ax.plot(ks, list(elbow.values()), marker="o", linewidth=2)
    ax.axvline(3, linestyle="--", alpha=.65, label="Assignment K = 3")
    ax.set(title="Elbow method — K-Means inertia", xlabel="Number of clusters (K)",
           ylabel="Inertia", xticks=ks)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "elbow_method.svg", bbox_inches="tight")
    plt.close(fig)

    bundle = {"scaler": scaler, "kmeans": kmeans, "pca": pca,
              "kmeans_pca": kmeans_pca, "feature_names": feature_names,
              "target_names": target_names, "random_state": RANDOM_STATE}
    model_path = output_dir / "iris_kmeans_pipeline.joblib"
    dump(bundle, model_path)
    loaded = load(model_path)
    reloaded = loaded["kmeans"].predict(loaded["scaler"].transform(X))
    reload_verified = bool(np.array_equal(cluster_ids, reloaded))

    metrics = {
        "dataset": "Iris (scikit-learn built-in; UCI Iris data)",
        "samples": int(X.shape[0]), "features": int(X.shape[1]),
        "feature_names": feature_names, "true_species": target_names,
        "n_clusters": N_CLUSTERS, "random_state": RANDOM_STATE,
        "scaling": "StandardScaler", "pca_components": 2,
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "pca_total_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "cluster_centers_scaled": kmeans.cluster_centers_.tolist(),
        "cluster_centers_original_units": centers.tolist(),
        "elbow_inertia": elbow,
        "adjusted_rand_index_4d": ari_4d, "adjusted_rand_index_pca_2d": ari_pca,
        "silhouette_score_4d": silhouette_4d, "silhouette_score_pca_2d": silhouette_pca,
        "model_save_load_verified": reload_verified,
        "note": "Cluster IDs are arbitrary; ARI compares partitions without matching numeric IDs."
    }
    (output_dir / "clustering_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = f"""# Week 3 — Iris Flower Clustering Results

## Dataset
- Samples: {len(X)}
- Features: {len(feature_names)} ({", ".join(feature_names)})
- Species: {", ".join(target_names)}

## Method
1. Standardize the four numeric features with `StandardScaler`.
2. Fit K-Means with `k=3` and `random_state=42` on the scaled 4D features.
3. Apply PCA to reduce the scaled features to two principal components.
4. Fit a second K-Means model on the 2D PCA representation.
5. Compare both discovered partitions with true species using Adjusted Rand Index (ARI).

## Results
| Metric | K-Means 4D | K-Means PCA 2D |
|---|---:|---:|
| Adjusted Rand Index | {ari_4d:.4f} | {ari_pca:.4f} |
| Silhouette score | {silhouette_4d:.4f} | {silhouette_pca:.4f} |

PCA explained variance: PC1 = {pca.explained_variance_ratio_[0]:.4f}; PC2 = {pca.explained_variance_ratio_[1]:.4f}; total = {pca.explained_variance_ratio_.sum():.4f}.

## Interpretation
- ARI measures agreement with known species labels and is unaffected by arbitrary cluster numbering.
- Silhouette score measures cluster separation; higher values generally indicate better-defined clusters.
- The first two principal components retain {pca.explained_variance_ratio_.sum():.2%} of standardized feature variance.
- The elbow plot displays inertia for K=1 through K=8. The assignment explicitly requires K=3.

## Model persistence
The scaler, both K-Means models, and PCA transformer are saved in `iris_kmeans_pipeline.joblib`. The script reloads the bundle and verifies predictions are unchanged: **{reload_verified}**.

## Reproduce
```bash
pip install -r requirements.txt
python src/iris_clustering.py
python -m pytest -q
```
"""
    (output_dir / "model_report.md").write_text(report, encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = run_iris_clustering()
    print(json.dumps({
        "samples": result["samples"], "features": result["features"],
        "ari_4d": result["adjusted_rand_index_4d"],
        "ari_pca_2d": result["adjusted_rand_index_pca_2d"],
        "pca_variance": result["pca_total_explained_variance"],
        "model_reload_verified": result["model_save_load_verified"],
    }, indent=2))
