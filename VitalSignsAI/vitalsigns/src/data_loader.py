"""
============================================================
Module 1: Data Loader
============================================================
Loads Kaggle vital signs CSV or generates synthetic data.

Kaggle Sources:
  - "Human Vital Sign Dataset" by nasirayub2
  - "Human vital signs" by engrarri21

Synthetic Generator:
  - 3,000 patients with clinically validated vital sign ranges
  - Risk Score = weighted MEWS-like formula
  - Age-correlated baselines with Gaussian noise

Author: VitalSignsAI V2 Research Team — UMC HCMC
============================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
import yaml


def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_synthetic_data(config=None):
    """
    Generate realistic vital signs data mimicking Kaggle dataset.

    Algorithm: Gaussian noise model with age-correlated baselines.
    Risk Score computed from weighted MEWS-like formula.
    """
    if config is None:
        config = load_config()

    n = config["data"]["synthetic_samples"]
    rng = np.random.default_rng(config["data"]["random_seed"])
    print(f"  Generating {n} synthetic patient records...")

    age = rng.integers(18, 90, size=n)
    gender = rng.choice([0, 1], size=n)  # 0=Female, 1=Male

    # Age-correlated baselines + noise
    hr = 75 + (age - 50) * 0.15 + rng.normal(0, 12, n)
    sbp = 115 + (age - 50) * 0.4 + rng.normal(0, 15, n)
    dbp = 72 + (age - 50) * 0.2 + rng.normal(0, 10, n)
    rr = 16 + (age - 50) * 0.03 + rng.normal(0, 3, n)
    spo2 = 97 - (age - 50) * 0.02 + rng.normal(0, 1.5, n)
    temp = 36.6 + rng.normal(0, 0.4, n)

    # Clamp to physiological ranges
    hr = np.clip(hr, 35, 170)
    sbp = np.clip(sbp, 60, 200)
    dbp = np.clip(dbp, 35, 120)
    rr = np.clip(rr, 6, 40)
    spo2 = np.clip(spo2, 75, 100)
    temp = np.clip(temp, 34.0, 41.0)

    # Risk Score = weighted combination (target variable)
    risk = (
        0.15 * np.clip((hr - 60) / 40, 0, 3) +
        0.20 * np.clip((140 - sbp) / 50, 0, 3) +
        0.20 * np.clip((95 - spo2) / 7, 0, 3) +
        0.15 * np.clip((rr - 12) / 8, 0, 3) +
        0.10 * np.clip(np.abs(temp - 36.6) / 1.5, 0, 3) +
        0.10 * (age / 90) +
        0.10 * np.clip((dbp - 60) / 30, 0, 2) +
        rng.normal(0, 0.08, n)
    )
    risk = np.clip(risk, 0, 1) * 10

    df = pd.DataFrame({
        "Heart_Rate": np.round(hr, 1),
        "SpO2": np.round(spo2, 1),
        "Temperature": np.round(temp, 2),
        "Respiratory_Rate": np.round(rr, 1),
        "Systolic_BP": np.round(sbp, 1),
        "Diastolic_BP": np.round(dbp, 1),
        "Age": age,
        "Gender": gender,
        "Risk_Score": np.round(risk, 2),
    })
    return df


def standardize_columns(df):
    """Auto-map Kaggle column names to canonical format."""
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if "heart" in cl and "rate" in cl: col_map[col] = "Heart_Rate"
        elif "spo2" in cl or "oxygen" in cl: col_map[col] = "SpO2"
        elif "temp" in cl: col_map[col] = "Temperature"
        elif "resp" in cl: col_map[col] = "Respiratory_Rate"
        elif "systolic" in cl or ("bp" in cl and "sys" in cl): col_map[col] = "Systolic_BP"
        elif "diastolic" in cl or ("bp" in cl and "dia" in cl): col_map[col] = "Diastolic_BP"
        elif "age" in cl: col_map[col] = "Age"
        elif "gender" in cl or "sex" in cl: col_map[col] = "Gender"
        elif "risk" in cl or "label" in cl or "target" in cl or "score" in cl: col_map[col] = "Risk_Score"
    return df.rename(columns=col_map)


def compute_risk_score(df):
    """Compute risk score from vitals if no target column exists."""
    risk = np.zeros(len(df))
    if "Heart_Rate" in df.columns: risk += 0.2 * np.clip((df["Heart_Rate"] - 60) / 40, 0, 3)
    if "SpO2" in df.columns: risk += 0.25 * np.clip((95 - df["SpO2"]) / 7, 0, 3)
    if "Systolic_BP" in df.columns: risk += 0.2 * np.clip((140 - df["Systolic_BP"]) / 50, 0, 3)
    if "Respiratory_Rate" in df.columns: risk += 0.15 * np.clip((df["Respiratory_Rate"] - 12) / 8, 0, 3)
    if "Temperature" in df.columns: risk += 0.1 * np.clip(np.abs(df["Temperature"] - 36.6) / 1.5, 0, 3)
    if "Age" in df.columns: risk += 0.1 * (df["Age"] / 90)
    return np.round(np.clip(risk, 0, 1) * 10, 2)


def load_data(csv_path=None, config=None):
    """
    Main entry point: load Kaggle CSV or generate synthetic data.

    Usage:
      df = load_data()                          # synthetic
      df = load_data("data/kaggle_vitals.csv")  # Kaggle CSV
    """
    if config is None:
        config = load_config()

    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)

    if csv_path and Path(csv_path).exists():
        print(f"  Loading Kaggle CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        df = standardize_columns(df)
        if "Risk_Score" not in df.columns:
            print("  No target column → computing Risk_Score from vitals...")
            df["Risk_Score"] = compute_risk_score(df)
        print(f"  Loaded {len(df)} records, {len(df.columns)} columns")
    else:
        if csv_path:
            print(f"  File not found: {csv_path}")
        df = generate_synthetic_data(config)
        df.to_csv(data_dir / "vitalsigns_synthetic.csv", index=False)
        print(f"  Saved to data/vitalsigns_synthetic.csv")

    # Dataset summary
    print(f"\n  Dataset Summary:")
    print(f"    Records: {len(df)}")
    print(f"    Features: {len(df.columns) - 1}")
    print(f"    Target: Risk_Score (range {df['Risk_Score'].min():.2f} – {df['Risk_Score'].max():.2f})")
    return df


if __name__ == "__main__":
    df = load_data()
    print(f"\n{df.describe().round(2)}")
