# Customer Segmentation — Results

- Dataset rows after cleaning: **200**
- Features: **Age, Annual Income, Spending Score**
- Algorithm: **K-Means**, K = **5**
- Silhouette score: **0.4166**
- Davies–Bouldin score: **0.8746**
- Calinski–Harabasz score: **125.10**
- Model save/reload prediction check: **True**

## Cluster profiles
|   Cluster |   Customers |   Average_Age |   Average_Annual_Income |   Average_Spending_Score | Spending_Tier   |
|----------:|------------:|--------------:|------------------------:|-------------------------:|:----------------|
|         0 |          20 |       46.25   |                 26.75   |                  18.35   | Low Spenders    |
|         1 |          54 |       25.1852 |                 41.0926 |                  62.2407 | High Spenders   |
|         2 |          40 |       32.875  |                 86.1    |                  81.525  | High Spenders   |
|         3 |          39 |       39.8718 |                 86.1026 |                  19.359  | Low Spenders    |
|         4 |          47 |       55.6383 |                 54.383  |                  48.8511 | Medium Spenders |

## Interpretation
Spending tiers are assigned from each cluster's average spending score: below 40 = Low, 40–60 = Medium, above 60 = High. The tiers are descriptive labels for this dataset, not universal customer definitions. Cluster IDs themselves are arbitrary.

## Reproduce
```bash
python src/customer_segmentation.py
```
