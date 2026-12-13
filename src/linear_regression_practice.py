"""Week 1 practice: train/test split and simple linear regression."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "housing_sample.csv"
PLOT_PATH = ROOT / "outputs" / "figures" / "housing_regression.png"


def main():
    data = pd.read_csv(DATA_PATH)
    print("--- First 10 rows ---")
    print(data.head(10).to_string(index=False))
    print("\n--- Dataset summary ---")
    data.info()
    print(data.describe().to_string())

    X = data[["area_sqft"]]
    y = data["price_lakh"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n--- Linear Regression evaluation ---")
    print(f"R² score: {r2_score(y_test, predictions):.3f}")
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f} lakh")
    print(f"Intercept: {model.intercept_:.3f}")
    print(f"Coefficient: {model.coef_[0]:.5f} lakh per sq ft")

    sample_area = pd.DataFrame({"area_sqft": [1500]})
    predicted_price = model.predict(sample_area)[0]
    print(f"Predicted illustrative price for 1,500 sq ft: ₹{predicted_price:.2f} lakh")

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(X, y, label="Illustrative data")
    line_x = pd.DataFrame({"area_sqft": sorted(data["area_sqft"])})
    ax.plot(line_x, model.predict(line_x), label="Linear regression")
    ax.set(title="House area vs illustrative price", xlabel="Area (sq ft)",
           ylabel="Price (₹ lakh)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"Plot saved to {PLOT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
