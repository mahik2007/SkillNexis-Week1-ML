<p align="center">
  <img src="https://img.shields.io/badge/SKILL_NEXIS-WEEK_01_%2B_04-7C3AED?style=for-the-badge&labelColor=111827" />
  <img src="https://img.shields.io/badge/MACHINE_LEARNING-PYTHON-2563EB?style=for-the-badge&labelColor=111827" />
</p>

<h1 align="center">Machine Learning Lab ⚡</h1>
<p align="center">
  <b>Data preparation · Classification · Regression · Unsupervised ML</b><br>
  Skill Nexis · Machine Learning & AI Internship
</p>

<p align="center">
  <a href="https://github.com/mahik2007/SkillNexis-Week1-ML/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/mahik2007/SkillNexis-Week1-ML/tests.yml?style=flat&logo=githubactions&label=CI" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=flat&logo=pytest">
</p>

---

## 🗺️ Learning roadmap

\`\`\`mermaid
flowchart LR
    A["01 · Data preparation"] --> B["02 · Classification"]
    B --> C["03 · Regression"] --> D["04 · Clustering + PCA"] --> E["05 · Customer segmentation + SVM"]
    A1["Titanic cleaning"] -.-> A
    B1["Logistic · Tree · KNN"] -.-> B
    C1["House price prediction"] -.-> C
    D1["Iris · K-Means · PCA"] -.-> D
    E1["Mall customers · K-Means · SVM tuning"] -.-> E
\`\`\`

## 01 · Titanic Data Preparation

<sub>Week 1 · Pandas · missing values · categorical encoding · visualisation</sub>

\`\`\`mermaid
flowchart TD
    A["Titanic CSV"] --> B["Inspect data"]
    B --> C["Handle missing values"]
    C --> D["Median + mode imputation"]
    D --> E["Label + one-hot encoding"]
    E --> F["Visualise & export"]
\`\`\`

[Preprocessing script](src/titanic_preprocessing.py) · [Week 1 notebook](notebooks/week1_walkthrough.ipynb)

## 02 · Titanic Survival Classification

<sub>Week 2 · Logistic Regression · Decision Tree · KNN</sub>

\`\`\`mermaid
flowchart TD
    A["Titanic dataset"] --> B["Select features + target"]
    B --> C["Stratified train/test split"]
    C --> D["Impute · scale · encode"]
    D --> E["Train Logistic Regression"]
    D --> F["Train Decision Tree"]
    D --> G["Train KNN"]
    F --> H["Tune max_depth with 5-fold CV"]
    E --> I["Accuracy · precision · recall · F1"]
    F --> I
    G --> I
    H --> I
    I --> J["Confusion matrix + comparison"]
\`\`\`

**Model evaluation**
- Logistic Regression: confusion matrix and classification metrics.
- Decision Tree vs KNN: held-out test accuracy comparison.
- Decision Tree: <code>max_depth</code> selected using cross-validation on training data.

<p align="center">
  <img src="outputs/week2/figures/logistic_confusion_matrix.png" width="47%" alt="Logistic Regression confusion matrix">
  <img src="outputs/week2/figures/model_accuracy_comparison.png" width="47%" alt="Classification model accuracy comparison">
</p>
<p align="center">
  <img src="outputs/week2/figures/decision_tree_depth_tuning.png" width="70%" alt="Decision Tree max depth cross-validation tuning">
</p>

[Classification script](src/titanic_classification.py) · [Week 2 notebook](notebooks/week2_classification_walkthrough.ipynb) · [Metrics JSON](outputs/week2/classification_results.json)

## 03 · House Price Prediction

<sub>Week 2 mini-project · Kaggle Ames Housing · Linear Regression</sub>

\`\`\`mermaid
flowchart TD
    A["Kaggle train.csv"] --> B["Inspect features + SalePrice"]
    B --> C["80 / 20 train-test split"]
    C --> D["Impute + one-hot encode"]
    D --> E["Fit Linear Regression"]
    E --> F["Predict SalePrice"]
    F --> G["R² · MAE · RMSE"]
    F --> H["Actual vs predicted plot"]
\`\`\`

<p align="center">
  <img src="outputs/week2/house_prices/actual_vs_predicted.svg" width="75%" alt="House prices actual versus predicted plot">
</p>
<p align="center">
  <img src="outputs/week2/house_prices/residuals.svg" width="75%" alt="House price regression residual plot">
</p>

**Actual Kaggle run · 1,460 rows · 79 features · 80/20 split**

| Metric | Held-out test result |
|:--|--:|
| R² | **0.8723** |
| MAE | **$20,470.60** |
| RMSE | **$31,293.39** |

[Evaluation report](outputs/week2/house_prices/model_report.md) · [Metrics JSON](outputs/week2/house_prices/regression_metrics.json)


[House price model](src/house_price_prediction.py) · [House price notebook](notebooks/week2_house_price_walkthrough.ipynb)

**Dataset setup:** Download <code>train.csv</code> from the [official Kaggle competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place it at:

\`\`\`text
data/raw/house_prices/train.csv
\`\`\`

The Kaggle competition data is intentionally not committed to this public repository. Download it through your own Kaggle account and follow the competition's data rules.

## 04 · Iris Flower Clustering

<sub>Week 3 · Unsupervised learning · K-Means · PCA · model persistence</sub>

```mermaid
flowchart TD
    A["Iris dataset · 150 rows"] --> B["StandardScaler"]
    B --> C["K-Means · k = 3"]
    B --> D["PCA · 4D → 2D"]
    C --> E["Cluster assignments + centres"]
    D --> F["2D visualisation"]
    D --> G["K-Means on PCA space"]
    E --> H["ARI + silhouette comparison"]
    G --> H
    F --> H
    H --> I["Save / reload model with joblib"]
```

**Actual run results**

| Metric | 4D K-Means | PCA 2D K-Means |
|---|---:|---:|
| Adjusted Rand Index | 0.6201 | 0.6201 |
| Silhouette score | 0.4599 | 0.5092 |

<sub>PCA retains **95.81%** of the standardised feature variance in two components. ARI compares partitions without assuming cluster IDs match species IDs.</sub>

<p align="center">
  <img src="outputs/week3/figures/kmeans_pca_clusters.svg" width="48%" alt="Iris K-Means clusters projected into PCA space">
  <img src="outputs/week3/figures/true_species_pca.svg" width="48%" alt="Iris true species projected into PCA space">
</p>
<p align="center">
  <img src="outputs/week3/figures/elbow_method.svg" width="70%" alt="K-Means elbow method">
</p>

[Week 3 implementation](src/iris_clustering.py) · [Jupyter walkthrough](notebooks/week3_iris_clustering.ipynb) · [Metrics](outputs/week3/clustering_metrics.json) · [Results report](outputs/week3/model_report.md)

## 05 · Customer Insights — Major Capstone

<sub>Week 4 · Mall Customers · K-Means · Business analytics</sub>

A customer segmentation study that groups mall customers by age, annual income and spending score. The labels describe each cluster's average spending tier; they are not pre-existing target labels.

```mermaid
flowchart TD
    A["Mall Customers CSV"] --> B["Validate · clean · inspect"]
    B --> C["Select Age · Income · Spending"]
    C --> D["StandardScaler"]
    D --> E["Elbow + silhouette diagnostics"]
    E --> F["K-Means · K = 5"]
    F --> G["Cluster profiles + spending tiers"]
    G --> H["Charts · business insights"]
    H --> I["Save model with joblib"]
```

**Outputs**
- Cluster profiles and customer-level segment assignments.
- Elbow, income-vs-spending, age-vs-spending and 3D cluster charts.
- Silhouette, Davies–Bouldin and Calinski–Harabasz metrics.
- Reusable saved K-Means + scaler pipeline.

<p align="center">
  <img src="outputs/week4/customer_segmentation/figures/income_spending_clusters.svg" width="48%" alt="Mall customer segments by income and spending">
  <img src="outputs/week4/customer_segmentation/figures/age_spending_clusters.svg" width="48%" alt="Mall customer segments by age and spending">
</p>
<p align="center">
  <img src="outputs/week4/customer_segmentation/figures/elbow_method.svg" width="65%" alt="Elbow method">
</p>

[Segmentation source](src/customer_segmentation.py) · [Notebook](notebooks/week4_customer_segmentation.ipynb) · [Results report](outputs/week4/customer_segmentation/model_report.md)

## 06 · SVM Model Evaluation & Optimization

<sub>Week 4 · Practice set · Wine dataset · Cross-validation · GridSearchCV</sub>

```mermaid
flowchart TD
    A["Wine classification dataset"] --> B["Stratified train / test split"]
    B --> C["StandardScaler + SVM Pipeline"]
    C --> D["5-fold cross_val_score"]
    C --> E["GridSearchCV: C · kernel · gamma"]
    E --> F["Best estimator"]
    F --> G["Held-out test evaluation"]
    G --> H["Save / reload with joblib"]
    H --> I["Predict unseen row"]
```

- Uses a scikit-learn built-in dataset so the exercise is reproducible without another download.
- Keeps scaling inside the pipeline to avoid data leakage.
- Reports baseline cross-validation, tuned CV and held-out test accuracy.
- Saves and reloads the full fitted pipeline before prediction.

[ SVM optimization source ](src/svm_model_optimization.py) · [Notebook](notebooks/week4_svm_optimization.ipynb) · [Evaluation report](outputs/week4/svm_optimization/model_report.md)

> **Video note:** The supplied beginner walkthrough demonstrates an Olympic medal prediction example using Linear Regression. It is treated as an end-to-end workflow reference; the capstone follows the three choices in the Week 4 assignment PDF.

## ▶️ Run locally

\`\`\`bash
git clone https://github.com/mahik2007/SkillNexis-Week1-ML.git
cd SkillNexis-Week1-ML

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# Week 1
python src/titanic_preprocessing.py

# Week 2 — classification
python src/titanic_classification.py

# Week 2 — house prices (after adding Kaggle train.csv)
python src/house_price_prediction.py

# Week 3 — Iris clustering + PCA
python src/iris_clustering.py

# Week 4 — customer segmentation capstone
python src/customer_segmentation.py

# Week 4 — SVM evaluation practice
python src/svm_model_optimization.py

# Tests
python -m pytest -q
\`\`\`

## 🧪 Quality checks

GitHub Actions runs the Week 1 preprocessing, Week 2 Titanic classification, Week 3 Iris clustering, Week 4 customer segmentation, Week 4 SVM optimization, and the full pytest suite on pushes and pull requests. The latest complete workflow passed. The housing pipeline is tested with a generated fixture; the full Kaggle run requires the separately downloaded competition data.

## 📁 Project structure

```text
data/
├── raw/titanic.csv
├── raw/Mall_Customers.csv
└── raw/house_prices/       # Kaggle data: local only
notebooks/
├── week1_walkthrough.ipynb
├── week2_classification_walkthrough.ipynb
├── week2_house_price_walkthrough.ipynb
├── week3_iris_clustering.ipynb
├── week4_customer_segmentation.ipynb
└── week4_svm_optimization.ipynb
src/
├── titanic_preprocessing.py
├── titanic_classification.py
├── house_price_prediction.py
├── iris_clustering.py
├── customer_segmentation.py
└── svm_model_optimization.py
tests/
├── test_preprocessing.py
├── test_classification.py
├── test_house_prices.py
├── test_iris_clustering.py
├── test_customer_segmentation.py
└── test_svm_optimization.py
outputs/                    # Generated reports, metrics, models & plots
```

---

<p align="center">
  <b>Built by Mahima Kumari</b><br>
  BS–MS · Artificial Intelligence & Cybersecurity · IIT Patna
  <br><br>
  <a href="https://github.com/mahik2007">GitHub</a> ·
  <a href="https://www.youtube.com/watch?v=VCJdg7YBbAQ">Week 2 learning video</a> · <a href="https://www.youtube.com/watch?v=Hr06nSA-qww">Week 4 project walkthrough</a>
</p>
