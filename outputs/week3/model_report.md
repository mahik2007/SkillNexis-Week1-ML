# Week 3 — Iris Flower Clustering Results

## Dataset
- Samples: 150
- Features: 4 (sepal length (cm), sepal width (cm), petal length (cm), petal width (cm))
- Species: setosa, versicolor, virginica

## Method
1. Standardize the four numeric features with `StandardScaler`.
2. Fit K-Means with `k=3` and `random_state=42` on the scaled 4D features.
3. Apply PCA to reduce the scaled features to two principal components.
4. Fit a second K-Means model on the 2D PCA representation.
5. Compare both discovered partitions with true species using Adjusted Rand Index (ARI).

## Results
| Metric | K-Means 4D | K-Means PCA 2D |
|---|---:|---:|
| Adjusted Rand Index | 0.6201 | 0.6201 |
| Silhouette score | 0.4599 | 0.5092 |

PCA explained variance: PC1 = 0.7296; PC2 = 0.2285; total = 0.9581.

## Interpretation
- ARI measures agreement with known species labels and is unaffected by arbitrary cluster numbering.
- Silhouette score measures cluster separation; higher values generally indicate better-defined clusters.
- The first two principal components retain 95.81% of standardized feature variance.
- The elbow plot displays inertia for K=1 through K=8. The assignment explicitly requires K=3.

## Model persistence
The scaler, both K-Means models, and PCA transformer are saved in `iris_kmeans_pipeline.joblib`. The script reloads the bundle and verifies predictions are unchanged: **True**.

## Reproduce
```bash
pip install -r requirements.txt
python src/iris_clustering.py
python -m pytest -q
```
