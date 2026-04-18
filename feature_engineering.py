"""
feature_engineering.py
Transforms raw supply chain data into model-ready features
using statistical methods and domain knowledge.
"""

import pandas as pd
import numpy as np
from scipy import stats


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lifecycle_map = {"New": 0, "Active": 1, "Maturing": 2, "End-of-Life": 3}
    df["lifecycle_encoded"] = df["lifecycle_stage"].map(lifecycle_map)
    df = pd.get_dummies(df, columns=["region", "category"], drop_first=True)
    return df


def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Demand trend: slope across 30/60/90 day windows
    df["demand_trend"] = (df["demand_last_30d"] - df["demand_last_90d"] / 3).round(2)

    # Demand volatility: coefficient of variation proxy
    demand_matrix = df[["demand_last_30d", "demand_last_60d", "demand_last_90d"]].values
    df["demand_cv"] = (demand_matrix.std(axis=1) / demand_matrix.mean(axis=1)).round(4)

    # Supplier reliability composite score
    df["supplier_reliability_score"] = (
        df["order_fulfillment_rate"] * 0.5 +
        (1 - df["lead_time_variance"].clip(0, 20) / 20) * 0.3 +
        (1 - df["historical_disruptions"].clip(0, 5) / 5) * 0.2
    ).round(4)

    # Spend z-score within category (flags abnormal spend)
    df["spend_zscore"] = df.groupby("category")["spend_usd"].transform(
        lambda x: stats.zscore(x, nan_policy="omit")
    ).round(3)

    # Inventory pressure flag
    df["low_inventory_flag"] = (df["inventory_turnover"] < df["inventory_turnover"].quantile(0.25)).astype(int)

    # Risk interaction feature
    df["risk_interaction"] = df["lead_time_variance"] * (1 - df["order_fulfillment_rate"])

    return df


def select_features(df: pd.DataFrame) -> tuple:
    feature_cols = [
        "lead_time_days", "lead_time_variance", "order_fulfillment_rate",
        "inventory_turnover", "historical_disruptions", "seasonality_index",
        "lifecycle_encoded", "supplier_reliability_score", "demand_cv",
        "demand_trend", "spend_zscore", "low_inventory_flag", "risk_interaction",
        "days_since_last_order"
    ] + [c for c in df.columns if c.startswith("region_") or c.startswith("category_")]

    feature_cols = [c for c in feature_cols if c in df.columns]
    return df[feature_cols], feature_cols


def run_pipeline(input_path: str, output_path: str):
    df = pd.read_csv(input_path)
    df = encode_categoricals(df)
    df = add_statistical_features(df)
    df.to_csv(output_path, index=False)
    print(f"Feature engineering complete -> {output_path}")
    print(f"Shape: {df.shape}")
    return df


if __name__ == "__main__":
    from pathlib import Path
    base = Path(__file__).parent.parent
    run_pipeline(
        input_path=base / "data/raw_supply_chain_data.csv",
        output_path=base / "data/processed_features.csv"
    )
