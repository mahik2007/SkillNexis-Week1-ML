"""Week 1 Titanic data inspection, cleaning, encoding and visualisation."""
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "titanic.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "titanic_cleaned.csv"
SUMMARY_PATH = ROOT / "outputs" / "dataset_summary.txt"
FIGURE_PATH = ROOT / "outputs" / "figures" / "age_distribution.png"
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"


def load_dataset(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load local Titanic CSV, downloading the public source if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Titanic CSV not found locally. Downloading the public dataset...")
        try:
            urllib.request.urlretrieve(DATA_URL, path)
        except Exception as exc:
            raise RuntimeError(
                "Could not download Titanic data. Check your internet connection "
                f"or place titanic.csv at {path}."
            ) from exc
    return pd.read_csv(path)


def build_one_hot_encoder():
    """Create a OneHotEncoder compatible with old and new scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def preprocess_titanic(df: pd.DataFrame):
    """Return cleaned dataframe and metadata about imputation/encoding."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    required = {"age", "sex", "embarked"}
    missing_columns = required - set(cleaned.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    missing_before = cleaned.isna().sum().sort_values(ascending=False)
    age_before = pd.to_numeric(cleaned["age"], errors="coerce").dropna()

    # Numeric columns: median imputation (robust to skew/outliers).
    numeric_columns = cleaned.select_dtypes(include="number").columns.tolist()
    numeric_fill_values = {}
    for column in numeric_columns:
        median_value = cleaned[column].median()
        if pd.notna(median_value):
            cleaned[column] = cleaned[column].fillna(median_value)
            numeric_fill_values[column] = float(median_value)

    # Categorical columns: most-frequent category imputation.
    categorical_columns = cleaned.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_fill_values = {}
    for column in categorical_columns:
        mode_values = cleaned[column].mode(dropna=True)
        if not mode_values.empty:
            fill_value = mode_values.iloc[0]
            cleaned[column] = cleaned[column].fillna(fill_value)
            categorical_fill_values[column] = str(fill_value)

    # Explicitly demonstrate LabelEncoder for Sex.
    sex_encoder = LabelEncoder()
    cleaned["sex_encoded"] = sex_encoder.fit_transform(cleaned["sex"].astype(str))

    # Explicitly demonstrate OneHotEncoder for Embarked.
    embarked_encoder = build_one_hot_encoder()
    embarked_matrix = embarked_encoder.fit_transform(cleaned[["embarked"]].astype(str))
    embarked_names = embarked_encoder.get_feature_names_out(["embarked"])
    embarked_encoded = pd.DataFrame(
        embarked_matrix, columns=embarked_names, index=cleaned.index
    ).astype(int)
    cleaned = pd.concat([cleaned, embarked_encoded], axis=1)

    metadata = {
        "missing_before": missing_before,
        "numeric_fill_values": numeric_fill_values,
        "categorical_fill_values": categorical_fill_values,
        "sex_classes": list(sex_encoder.classes_),
        "embarked_features": list(embarked_names),
        "age_before": age_before,
    }
    return cleaned, metadata


def save_age_plot(age_before: pd.Series, age_after: pd.Series, path: Path = FIGURE_PATH):
    """Save age distributions before and after numeric imputation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    axes[0].hist(age_before, bins=25, edgecolor="black")
    axes[0].set_title("Age before imputation")
    axes[0].set_xlabel("Age")
    axes[0].set_ylabel("Passenger count")
    axes[1].hist(age_after, bins=25, edgecolor="black")
    axes[1].set_title("Age after median imputation")
    axes[1].set_xlabel("Age")
    fig.suptitle("Titanic passenger age distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(df: pd.DataFrame, cleaned: pd.DataFrame, metadata: dict,
                  path: Path = SUMMARY_PATH):
    """Write an inspectable text report for the original and cleaned data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write("TITANIC DATASET — WEEK 1 INSPECTION REPORT\n")
        file.write("=" * 52 + "\n\n")
        file.write(f"Original shape: {df.shape}\n")
        file.write(f"Cleaned shape:  {cleaned.shape}\n\n")
        file.write("DATAFRAME INFO\n")
        file.write("-" * 52 + "\n")
        df.info(buf=file)
        file.write("\nDESCRIPTIVE STATISTICS\n")
        file.write("-" * 52 + "\n")
        file.write(df.describe(include="all").to_string())
        file.write("\n\nMISSING VALUES BEFORE CLEANING\n")
        file.write("-" * 52 + "\n")
        file.write(metadata["missing_before"].to_string())
        file.write("\n\nNUMERIC MEDIAN IMPUTATION VALUES\n")
        file.write(str(metadata["numeric_fill_values"]))
        file.write("\n\nCATEGORICAL MODE IMPUTATION VALUES\n")
        file.write(str(metadata["categorical_fill_values"]))
        file.write("\n\nSEX LABEL ENCODER CLASSES\n")
        file.write(str(metadata["sex_classes"]))
        file.write("\n\nEMBARKED ONE-HOT FEATURES\n")
        file.write(str(metadata["embarked_features"]))
        file.write("\n\nMissing values remaining in cleaned data: ")
        file.write(str(int(cleaned.isna().sum().sum())))
        file.write("\n")


def main():
    df = load_dataset()
    print("\n--- First 10 rows ---")
    print(df.head(10).to_string(index=False))
    print("\n--- DataFrame info ---")
    df.info()
    print("\n--- Descriptive statistics ---")
    print(df.describe(include="all").to_string())
    print("\n--- Missing values ---")
    print(df.isna().sum().to_string())

    cleaned, metadata = preprocess_titanic(df)
    save_age_plot(metadata["age_before"], cleaned["age"])
    write_summary(df, cleaned, metadata)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)

    print("\n--- Cleaning complete ---")
    print(f"Cleaned CSV: {CLEAN_PATH.relative_to(ROOT)}")
    print(f"Summary:     {SUMMARY_PATH.relative_to(ROOT)}")
    print(f"Age plot:    {FIGURE_PATH.relative_to(ROOT)}")
    print(f"Missing values remaining: {cleaned.isna().sum().sum()}")


if __name__ == "__main__":
    main()
