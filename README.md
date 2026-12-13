# Skill Nexis — Week 1: Machine Learning & AI Internship

**Author:** Mahima Kumari  
**Programme:** Machine Learning & AI Internship — Skill Nexis  
**Assignment:** Week 1 — Titanic Dataset Cleaning & ML Fundamentals

## Overview

This repository contains my Week 1 practical work on data inspection, data cleaning, categorical encoding, visualisation, and beginner-level linear regression.

The main assignment is a **Titanic dataset preprocessing project**. It prepares the dataset for later machine-learning work; it does **not** claim to train or evaluate a Titanic survival classifier.

## Assignment coverage

| Requirement | Implementation |
|---|---|
| Load a CSV using Pandas | Titanic dataset loader |
| Inspect data | `.info()`, `.describe()`, first 10 rows |
| Identify missing values | Missing-value counts before cleaning |
| Handle missing values | Median for numeric columns; mode for categorical columns |
| Encode `sex` | `LabelEncoder` |
| Encode `embarked` | `OneHotEncoder` |
| Visualise age distribution | Before/after imputation histogram |
| Export cleaned data | `data/processed/titanic_cleaned.csv` |
| Practise train/test split and regression | Separate illustrative house-price exercise |

## Project structure

```text
.
├── data/
│   ├── housing_sample.csv
│   ├── raw/titanic.csv
│   └── processed/            # Generated cleaned CSV
├── notebooks/
│   └── week1_walkthrough.ipynb
├── outputs/
│   ├── figures/              # Generated charts
│   └── dataset_summary.txt   # Generated inspection report
├── src/
│   ├── titanic_preprocessing.py
│   └── linear_regression_practice.py
├── tests/
│   └── test_preprocessing.py
├── requirements.txt
└── SUBMISSION_CHECKLIST.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the Titanic preprocessing assignment

From the repository root:

```bash
python src/titanic_preprocessing.py
```

The 891-row Titanic CSV is included in `data/raw/titanic.csv`, so the main assignment can run without downloading the dataset. If the file is removed, the loader can attempt to download the public copy from the seaborn-data repository.

The script prints the first 10 records, dataframe information, descriptive statistics, and missing-value counts. It then imputes missing numeric values with the median, fills missing categorical values with the most frequent category, encodes `sex` and `embarked`, writes an age-distribution chart, and exports the cleaned CSV.

### Generated outputs

- `data/processed/titanic_cleaned.csv`
- `outputs/dataset_summary.txt`
- `outputs/figures/age_distribution.png`

## Run the Linear Regression practice

```bash
python src/linear_regression_practice.py
```

This exercise uses `data/housing_sample.csv`, a small illustrative dataset created for practice. It splits the data into training and testing sets, fits a `LinearRegression` model, reports R² and mean absolute error (MAE), predicts a price for a sample area, and saves a regression plot to `outputs/figures/housing_regression.png`.

**The housing values are synthetic/illustrative, not real estate market data.** R² is a regression metric, not classification accuracy.

## Run tests

```bash
python -m pytest -q
```

The preprocessing test checks that the cleaning function handles missing values and creates the expected encoded columns. GitHub Actions also runs the end-to-end Titanic preprocessing script and unit test whenever code is pushed to `main` or a pull request targets `main`.

## Implementation notes

- Median imputation is used for numeric columns because it is less affected by extreme values than the mean.
- Mode imputation is used for categorical columns.
- Label encoding is used for `sex` to demonstrate the specified course technique. One-hot encoding is used for the nominal `embarked` categories.
- The current exercise demonstrates preprocessing on the supplied dataset. In a production modelling workflow, fit preprocessing transformations on the training split only and apply the fitted transformations to validation/test data to prevent data leakage.
- The cleaned CSV is a preprocessing result, not evidence of model accuracy or a deployed prediction system.

## Learning references

- Skill Nexis Week 1 course materials supplied with the internship.
- [Python Machine Learning Tutorial (Data Science)](https://www.youtube.com/watch?v=7eh4d6sabA0)
- [Seaborn-data Titanic CSV](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)

---

Prepared as a learning assignment for the Skill Nexis Machine Learning & AI Internship. I will review and understand the implementation before submitting it.
