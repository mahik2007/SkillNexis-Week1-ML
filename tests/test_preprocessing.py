import pandas as pd
from src.titanic_preprocessing import preprocess_titanic


def test_preprocessing_fills_missing_values_and_encodes_categories():
    sample = pd.DataFrame({
        "age": [22.0, None, 30.0, 40.0],
        "sex": ["male", "female", "female", "male"],
        "embarked": ["S", "C", None, "S"],
        "fare": [7.25, 71.2, None, 15.0],
        "survived": [0, 1, 1, 0],
    })
    cleaned, metadata = preprocess_titanic(sample)

    assert cleaned.isna().sum().sum() == 0
    assert "sex_encoded" in cleaned.columns
    assert "embarked_C" in cleaned.columns
    assert "embarked_S" in cleaned.columns
    assert set(cleaned["sex_encoded"].unique()).issubset({0, 1})
    assert metadata["numeric_fill_values"]["age"] == 30.0
    assert metadata["categorical_fill_values"]["embarked"] == "S"
