# House Price Prediction — Evaluation Report

## Dataset
- Source: Kaggle — House Prices: Advanced Regression Techniques
- Records used: 1,460
- Original columns: 81
- Predictor features: 79 (the `Id` identifier was excluded)
- Target: `SalePrice`
- Split: 80% training (1,168 rows) / 20% test (292 rows)
- Random state: 42

## Method
A scikit-learn Pipeline combines preprocessing and Linear Regression. Numeric missing values are imputed with the training-set median. Categorical missing values are imputed with the training-set most frequent value and one-hot encoded. The preprocessing pipeline is fitted only on the training partition to avoid leakage.

## Held-out test results

| Metric | Result |
|---|---:|
| R² | 0.872329 |
| MAE | $20,470.60 |
| RMSE | $31,293.39 |

## Interpretation
The model explains approximately 87.23% of the variation in SalePrice in this held-out split. Its mean absolute prediction error is about $20.5k, while RMSE is higher because larger errors receive more weight.

These are evaluation results for one random 80/20 split, not a Kaggle leaderboard score or a guarantee of performance on unseen competition test data.

## Generated artifacts
- `actual_vs_predicted.png` and `actual_vs_predicted.svg`
- `residuals.png` and `residuals.svg`
- `regression_metrics.json`
- `test_predictions.csv`

The raw Kaggle `train.csv` is excluded from the repository. Download it separately and place it at `data/raw/house_prices/train.csv` to reproduce the run.
