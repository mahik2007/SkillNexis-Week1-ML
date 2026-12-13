# Skill Nexis — Week 1 & Week 2 submission checklist

## Week 1
- [ ] Run `python src/titanic_preprocessing.py`.
- [ ] Review the cleaned Titanic CSV, dataset summary, and age distribution chart.
- [ ] Run `python src/linear_regression_practice.py`.

## Week 2 — Titanic classification
- [ ] Run `python src/titanic_classification.py`.
- [ ] Review the Logistic Regression confusion matrix and classification metrics.
- [ ] Compare Logistic Regression, Decision Tree, and KNN test accuracy.
- [ ] Review the Decision Tree `max_depth` cross-validation chart and selected depth.

## Week 2 — House Price mini-project
- [ ] Download `train.csv` from the [official Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data).
- [ ] Place it at `data/raw/house_prices/train.csv`. Do not commit Kaggle competition files to this public repository.
- [ ] Run `python src/house_price_prediction.py`.
- [ ] Review R², MAE, RMSE, and the actual-vs-predicted chart.

## Week 3 — Iris clustering
- [ ] Run `python src/iris_clustering.py`.
- [ ] Verify K-Means uses `k=3` on the Iris dataset.
- [ ] Review the cluster centres, PCA 2D scatter plots, and elbow curve.
- [ ] Explain scaling, PCA explained variance, ARI, silhouette score, and why cluster IDs are arbitrary.
- [ ] Verify the fitted pipeline can be saved and reloaded with joblib.

## Final checks
- [ ] Run `python -m pytest -q`.
- [ ] Read the README and be ready to explain the preprocessing, model choices, train/test split, confusion matrix, accuracy, max_depth tuning, R², MAE, RMSE, K-Means, PCA, ARI, and silhouette score.
- [ ] Submit the public repository URL in Skill Nexis.
