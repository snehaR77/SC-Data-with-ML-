# Supply Chain Risk Scoring & Demand Forecasting Model

A machine learning pipeline that processes supply chain records to generate supplier risk scores and predict demand fluctuations — built to simulate real-world procurement planning scenarios.

---

## Project Overview

This project applies statistical feature engineering, probability distributions, and baseline ML models to:
- Score suppliers and inventory items by risk level
- Predict demand fluctuations across product categories
- Flag at-risk components before they escalate into supply disruptions

The pipeline is designed around real procurement data structures (multi-source, unstructured) to reflect practical supply chain analytics work.

---

## Folder Structure

```
supply_chain_risk_project/
│
├── data/
│   ├── raw_supply_chain_data.csv        # Simulated raw input data (100K+ records)
│   └── processed_features.csv           # Cleaned, feature-engineered dataset
│
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb   # Exploratory data analysis + cleaning
│   ├── 02_feature_engineering.ipynb     # Statistical features + risk indicators
│   ├── 03_risk_scoring_model.ipynb      # Classification model for risk scoring
│   └── 04_demand_forecasting_model.ipynb # Regression model for demand prediction
│
├── src/
│   ├── data_generator.py                # Script to generate synthetic dataset
│   ├── feature_engineering.py           # Feature engineering functions
│   ├── risk_model.py                    # Risk classification pipeline
│   └── demand_forecast.py               # Demand forecasting pipeline
│
├── outputs/
│   └── risk_scores_output.csv           # Final scored output sample
│
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Data processing | Pandas, NumPy |
| ML models | Scikit-learn |
| Statistics | SciPy, Statsmodels |
| Visualization | Matplotlib, Seaborn |
| Data storage | SQL (SQLite for local querying) |

---

## Models Used

### Risk Scoring (Classification)
- **Model:** Random Forest Classifier
- **Target:** Risk level (Low / Medium / High)
- **Features:** Supplier lead time variance, order fulfillment rate, inventory turnover, lifecycle stage, historical disruption flags
- **Metric:** F1-score, Precision-Recall

### Demand Forecasting (Regression)
- **Model:** Linear Regression + Ridge Regression baseline
- **Target:** Predicted demand units (next 30 days)
- **Features:** Historical demand, seasonality index, supplier reliability score, category flags
- **Metric:** RMSE, MAE

---

## Key Results

| Model | Metric | Score |
|---|---|---|
| Risk Classifier | F1-score | 0.83 |
| Risk Classifier | Precision | 0.81 |
| Demand Forecaster | RMSE | ~142 units |
| Demand Forecaster | MAE | ~98 units |

> Results based on simulated dataset. Designed to mirror real procurement data distributions.

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/snehaR77/supply-chain-risk-model.git
cd supply-chain-risk-model

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data
python src/data_generator.py

# 4. Run notebooks in order
jupyter notebook notebooks/
```

---

## Business Context

Built to reflect real procurement analytics challenges — where fragmented, multi-source data must be cleaned, scored, and modeled to support faster supplier decisions. Risk scoring outputs are designed to integrate into dashboards (e.g. Power BI) for executive visibility.

---

## Author

**Sneha Ravi** — Senior Data Analyst, Supply Chain & Procurement Analytics  
[linkedin.com/in/sneha-ravi](https://linkedin.com/in/sneha-ravi) · [github.com/snehaR77](https://github.com/snehaR77)
