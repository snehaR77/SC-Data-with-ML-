"""
data_generator.py
Generates a synthetic supply chain dataset of 100,000+ records
mimicking real procurement data structures.
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
N = 100_000

CATEGORIES = ["Electronics", "Mechanical", "Packaging", "Raw Material", "Consumables"]
REGIONS = ["EMEA", "APAC", "Americas"]
LIFECYCLE = ["Active", "Maturing", "End-of-Life", "New"]
SUPPLIERS = [f"SUP_{str(i).zfill(4)}" for i in range(1, 301)]


def generate_data(n=N):
    df = pd.DataFrame({
        "record_id": range(1, n + 1),
        "supplier_id": np.random.choice(SUPPLIERS, n),
        "category": np.random.choice(CATEGORIES, n, p=[0.30, 0.25, 0.20, 0.15, 0.10]),
        "region": np.random.choice(REGIONS, n, p=[0.40, 0.35, 0.25]),
        "lifecycle_stage": np.random.choice(LIFECYCLE, n, p=[0.50, 0.25, 0.15, 0.10]),
        "lead_time_days": np.random.normal(loc=21, scale=7, size=n).clip(1, 90).astype(int),
        "lead_time_variance": np.random.exponential(scale=4, size=n).round(2),
        "order_fulfillment_rate": np.random.beta(a=8, b=2, size=n).round(4),
        "inventory_turnover": np.random.normal(loc=6, scale=2, size=n).clip(1, 20).round(2),
        "historical_disruptions": np.random.poisson(lam=0.8, size=n),
        "demand_last_30d": np.random.normal(loc=500, scale=150, size=n).clip(10).astype(int),
        "demand_last_60d": np.random.normal(loc=980, scale=200, size=n).clip(10).astype(int),
        "demand_last_90d": np.random.normal(loc=1450, scale=300, size=n).clip(10).astype(int),
        "seasonality_index": np.random.uniform(0.7, 1.4, size=n).round(3),
        "unit_cost_usd": np.random.lognormal(mean=3.5, sigma=1.2, size=n).round(2),
        "spend_usd": None,
        "days_since_last_order": np.random.randint(1, 180, size=n),
    })

    df["spend_usd"] = (df["demand_last_30d"] * df["unit_cost_usd"]).round(2)

    # Derive risk label based on business logic
    risk_score = (
        (df["lead_time_variance"] > 5).astype(int) * 2 +
        (df["order_fulfillment_rate"] < 0.80).astype(int) * 3 +
        (df["historical_disruptions"] > 1).astype(int) * 2 +
        (df["lifecycle_stage"] == "End-of-Life").astype(int) * 2 +
        (df["inventory_turnover"] < 3).astype(int) * 1
    )

    df["risk_label"] = pd.cut(
        risk_score,
        bins=[-1, 2, 5, 10],
        labels=["Low", "Medium", "High"]
    )

    df["demand_next_30d"] = (
        df["demand_last_30d"] * df["seasonality_index"] *
        np.random.normal(loc=1.0, scale=0.08, size=n)
    ).clip(0).astype(int)

    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)

    df = generate_data()
    out_path = out_dir / "raw_supply_chain_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} records -> {out_path}")
    print(df["risk_label"].value_counts())
