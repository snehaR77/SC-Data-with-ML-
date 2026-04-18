"""
risk_model.py
Trains and evaluates a Random Forest classifier
to predict supplier/inventory risk level (Low / Medium / High).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
import matplotlib.pyplot as plt
import seaborn as sns

from feature_engineering import add_statistical_features, encode_categoricals, select_features


def load_and_prepare(data_path: str):
    df = pd.read_csv(data_path)
    df = encode_categoricals(df)
    df = add_statistical_features(df)

    X, feature_cols = select_features(df)
    y_raw = df["risk_label"]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    return X, y, le, feature_cols


def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    return clf, X_train, X_test, y_train, y_test


def evaluate_model(clf, X_test, y_test, le, feature_cols, output_dir: Path):
    y_pred = clf.predict(X_test)

    print("=" * 50)
    print("RISK CLASSIFICATION — MODEL RESULTS")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    f1 = f1_score(y_test, y_pred, average="weighted")
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    print(f"Weighted F1:        {f1:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall:    {recall:.4f}")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Risk Classification — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    print(f"Confusion matrix saved.")

    # Feature importance plot
    importances = pd.Series(clf.feature_importances_, index=feature_cols)
    top_features = importances.nlargest(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    top_features.sort_values().plot(kind="barh", ax=ax, color="#378ADD")
    ax.set_title("Top 15 Feature Importances — Risk Model")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()
    print(f"Feature importance plot saved.")


def score_full_dataset(clf, X, le, output_dir: Path, raw_df: pd.DataFrame):
    probs = clf.predict_proba(X)
    preds = clf.predict(X)

    out = raw_df[["record_id", "supplier_id", "category", "region", "lifecycle_stage"]].copy()
    out["predicted_risk"] = le.inverse_transform(preds)
    for i, cls in enumerate(le.classes_):
        out[f"prob_{cls}"] = probs[:, i].round(4)

    out.to_csv(output_dir / "risk_scores_output.csv", index=False)
    print(f"Risk scores saved -> {output_dir / 'risk_scores_output.csv'}")
    print(out["predicted_risk"].value_counts())


if __name__ == "__main__":
    base = Path(__file__).parent.parent
    data_path = base / "data/raw_supply_chain_data.csv"
    output_dir = base / "outputs"
    output_dir.mkdir(exist_ok=True)

    X, y, le, feature_cols = load_and_prepare(data_path)
    clf, X_train, X_test, y_train, y_test = train_model(X, y)
    evaluate_model(clf, X_test, y_test, le, feature_cols, output_dir)

    raw_df = pd.read_csv(data_path)
    score_full_dataset(clf, X, le, output_dir, raw_df)
