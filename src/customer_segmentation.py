"""End-to-end Mall Customer Segmentation using K-Means."""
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
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Mall_Customers.csv"
OUTPUT_DIR = ROOT / "outputs" / "week4" / "customer_segmentation"
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
RANDOM_STATE = 42
N_CLUSTERS = 5

def load_customer_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the public Mall Customers CSV."""
    df = pd.read_csv(path)
    required = {"CustomerID", "Gender", *FEATURES}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.drop_duplicates().copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable customer rows remain after cleaning.")
    return df

def assign_spending_tier(score: float) -> str:
    """Translate average cluster spending score into the assignment's 3 tiers."""
    if score < 40:
        return "Low Spenders"
    if score <= 60:
        return "Medium Spenders"
    return "High Spenders"

def run_segmentation(data_path: str | Path = DATA_PATH,
                     output_dir: str | Path = OUTPUT_DIR) -> dict:
    df = load_customer_data(data_path)
    output_dir = Path(output_dir)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    X = df[FEATURES].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Compare candidate K values; use K=5 for the final segmentation run.
    inertias, silhouettes = {}, {}
    for k in range(2, 9):
        candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = candidate.fit_predict(X_scaled)
        inertias[str(k)] = float(candidate.inertia_)
        silhouettes[str(k)] = float(silhouette_score(X_scaled, labels))

    model = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=20)
    labels = model.fit_predict(X_scaled)
    df["Cluster"] = labels

    profiles = df.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Annual_Income=("Annual Income (k$)", "mean"),
        Average_Spending_Score=("Spending Score (1-100)", "mean"),
    ).reset_index()
    profiles["Spending_Tier"] = profiles["Average_Spending_Score"].map(assign_spending_tier)
    tier_lookup = profiles.set_index("Cluster")["Spending_Tier"].to_dict()
    df["Spending_Tier"] = df["Cluster"].map(tier_lookup)
    profiles.to_csv(output_dir / "cluster_profiles.csv", index=False)
    df.to_csv(output_dir / "customer_segments.csv", index=False)

    # Cluster centres converted back to the original units.
    centres = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    centres.insert(0, "Cluster", range(N_CLUSTERS))
    centres.to_csv(output_dir / "cluster_centres.csv", index=False)

    # Elbow curve.
    fig, ax = plt.subplots(figsize=(8, 5))
    ks = [int(k) for k in inertias]
    ax.plot(ks, list(inertias.values()), marker="o", linewidth=2)
    ax.axvline(N_CLUSTERS, linestyle="--", label=f"Selected K = {N_CLUSTERS}")
    ax.set(title="Elbow Method — Mall Customer Segmentation",
           xlabel="Number of clusters (K)", ylabel="Inertia (WCSS)", xticks=ks)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "elbow_method.svg", bbox_inches="tight")
    plt.close(fig)

    # Main business-facing chart: income vs spending.
    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster_id in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == cluster_id]
        ax.scatter(subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                   s=58, alpha=.82, label=f"Cluster {cluster_id}")
    centres_plot = scaler.inverse_transform(model.cluster_centers_)
    ax.scatter(centres_plot[:, 1], centres_plot[:, 2], marker="X", s=230,
               c="black", edgecolor="white", linewidth=1, label="Centroids")
    ax.set(title="Customer Segments by Annual Income & Spending",
           xlabel="Annual Income (k$)", ylabel="Spending Score (1–100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "income_spending_clusters.svg", bbox_inches="tight")
    plt.close(fig)

    # Age vs spending view, as requested in the assignment.
    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster_id in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == cluster_id]
        ax.scatter(subset["Age"], subset["Spending Score (1-100)"],
                   s=58, alpha=.82, label=f"Cluster {cluster_id}")
    ax.set(title="Customer Segments by Age & Spending",
           xlabel="Age", ylabel="Spending Score (1–100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "age_spending_clusters.svg", bbox_inches="tight")
    plt.close(fig)

    # Three-dimensional view of the assignment's three segmentation dimensions.
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(df["Age"], df["Annual Income (k$)"],
                         df["Spending Score (1-100)"], c=labels,
                         cmap="viridis", s=45, alpha=.85)
    ax.set(title="3D Customer Segmentation",
           xlabel="Age", ylabel="Annual Income (k$)", zlabel="Spending Score")
    fig.colorbar(scatter, ax=ax, pad=.1, label="Cluster")
    fig.tight_layout()
    fig.savefig(figures / "customer_segments_3d.svg", bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "dataset": "Mall Customers",
        "rows_after_cleaning": int(len(df)),
        "features": FEATURES,
        "clusters": N_CLUSTERS,
        "random_state": RANDOM_STATE,
        "inertia_by_k": inertias,
        "silhouette_by_k": silhouettes,
        "selected_k_silhouette": float(silhouette_score(X_scaled, labels)),
        "davies_bouldin_score": float(davies_bouldin_score(X_scaled, labels)),
        "calinski_harabasz_score": float(calinski_harabasz_score(X_scaled, labels)),
        "spending_tier_thresholds": {"low": "< 40", "medium": "40–60", "high": "> 60"},
        "cluster_profiles": profiles.to_dict(orient="records"),
    }
    (output_dir / "segmentation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    bundle = {"scaler": scaler, "kmeans": model, "features": FEATURES,
              "spending_tier_thresholds": metrics["spending_tier_thresholds"]}
    dump(bundle, output_dir / "customer_segmentation.joblib")
    restored = load(output_dir / "customer_segmentation.joblib")
    reloaded = restored["kmeans"].predict(restored["scaler"].transform(X))
    metrics["model_save_load_verified"] = bool(np.array_equal(labels, reloaded))
    (output_dir / "segmentation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = f"""# Customer Segmentation — Results

- Dataset rows after cleaning: **{len(df)}**
- Features: **Age, Annual Income, Spending Score**
- Algorithm: **K-Means**, K = **{N_CLUSTERS}**
- Silhouette score: **{metrics['selected_k_silhouette']:.4f}**
- Davies–Bouldin score: **{metrics['davies_bouldin_score']:.4f}**
- Calinski–Harabasz score: **{metrics['calinski_harabasz_score']:.2f}**
- Model save/reload prediction check: **{metrics['model_save_load_verified']}**

## Cluster profiles
{profiles.to_markdown(index=False)}

## Interpretation
Spending tiers are assigned from each cluster's average spending score: below 40 = Low, 40–60 = Medium, above 60 = High. The tiers are descriptive labels for this dataset, not universal customer definitions. Cluster IDs themselves are arbitrary.

## Reproduce
```bash
python src/customer_segmentation.py
```
"""
    (output_dir / "model_report.md").write_text(report, encoding="utf-8")
    return metrics

if __name__ == "__main__":
    result = run_segmentation()
    print(json.dumps({k: result[k] for k in [
        "rows_after_cleaning", "clusters", "selected_k_silhouette",
        "davies_bouldin_score", "calinski_harabasz_score",
        "model_save_load_verified"
    ]}, indent=2))
