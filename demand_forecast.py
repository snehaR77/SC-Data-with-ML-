"""
demand_forecast.py
Trains and evaluates regression models to predict
demand for the next 30 days per supply chain record.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from feature_engineering import add_statistical_features, encode_categoricals, select_features


FORECAST_FEATURES = [
    "demand_last_30d", "demand_last_60d", "demand_last_90d",
    "seasonality_index", "lead_time_days", "order_fulfillment_rate",
    "supplier_reliability_score", "demand_cv", "demand_trend",
    "inventory_turnover", "days_since_last_order"
]


def load_and_prepare(data_path: str):
    df = pd.read_csv(data_path)
    df = encode_categoricals(df)
    df = add_statistical_features(df)

    available = [f for f in FORECAST_FEATURES if f in df.columns]
    X = df[available].fillna(0)
    y = df["demand_next_30d"]

    return X, y, available


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
        )
    }

    results = {}
    for name, model in models.items():
        if name in ("Linear Regression", "Ridge Regression"):
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {"model": model, "y_pred": y_pred, "RMSE": rmse, "MAE": mae, "R2": r2}
        print(f"{name:25s} | RMSE: {rmse:8.2f} | MAE: {mae:7.2f} | R²: {r2:.4f}")

    return results, X_test, y_test, scaler


def plot_results(results, y_test, output_dir: Path):
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best = results[best_name]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Actual vs Predicted
    sample = np.random.choice(len(y_test), size=500, replace=False)
    axes[0].scatter(
        np.array(y_test)[sample], best["y_pred"][sample],
        alpha=0.4, s=10, color="#378ADD"
    )
    lims = [min(y_test.min(), best["y_pred"].min()), max(y_test.max(), best["y_pred"].max())]
    axes[0].plot(lims, lims, "r--", linewidth=1)
    axes[0].set_xlabel("Actual Demand")
    axes[0].set_ylabel("Predicted Demand")
    axes[0].set_title(f"Actual vs Predicted — {best_name}")

    # Model comparison bar chart
    model_names = list(results.keys())
    rmse_vals = [results[m]["RMSE"] for m in model_names]
    axes[1].barh(model_names, rmse_vals, color=["#B5D4F4", "#378ADD", "#185FA5"])
    axes[1].set_xlabel("RMSE (lower is better)")
    axes[1].set_title("Model Comparison — RMSE")
    for i, v in enumerate(rmse_vals):
        axes[1].text(v + 1, i, f"{v:.1f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / "demand_forecast_results.png", dpi=150)
    plt.close()
    print("Forecast results plot saved.")


if __name__ == "__main__":
    base = Path(__file__).parent.parent
    data_path = base / "data/raw_supply_chain_data.csv"
    output_dir = base / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("=" * 55)
    print("DEMAND FORECASTING — MODEL RESULTS")
    print("=" * 55)

    X, y, features = load_and_prepare(data_path)
    results, X_test, y_test, scaler = train_models(X, y)
    plot_results(results, y_test, output_dir)
