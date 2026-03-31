"""
============================================================
Module 2: Feature Engineering
============================================================
Transforms 8 raw features → 14 total features.

New Features (6):
  1. Shock Index      = HR / SBP
  2. MAP              = DBP + (SBP - DBP) / 3
  3. Pulse Pressure   = SBP - DBP
  4. Rate-Pressure    = HR × SBP / 1000
  5. SpO2 Deficit     = 100 - SpO2
  6. Temp Deviation   = |Temp - 36.6|

Preprocessing:
  - Median imputation for NaN
  - Gender encoding (string → binary)
  - StandardScaler (z-score normalization)

Author: VitalSignsAI V2 — UMC HCMC
============================================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
import yaml


def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def engineer_features(df):
    """
    Create 6 clinical composite features from raw vitals.
    Returns: df with 14 features + Risk_Score target.
    """
    print("  Engineering features...")
    df = df.copy()

    # Clinical composites
    if "Heart_Rate" in df.columns and "Systolic_BP" in df.columns:
        df["Shock_Index"] = df["Heart_Rate"] / df["Systolic_BP"].clip(lower=1)

    if "Systolic_BP" in df.columns and "Diastolic_BP" in df.columns:
        df["MAP"] = df["Diastolic_BP"] + (df["Systolic_BP"] - df["Diastolic_BP"]) / 3
        df["Pulse_Pressure"] = df["Systolic_BP"] - df["Diastolic_BP"]

    if "Heart_Rate" in df.columns and "Systolic_BP" in df.columns:
        df["Rate_Pressure_Product"] = df["Heart_Rate"] * df["Systolic_BP"] / 1000

    if "SpO2" in df.columns:
        df["SpO2_Deficit"] = 100 - df["SpO2"]

    if "Temperature" in df.columns:
        df["Temp_Deviation"] = np.abs(df["Temperature"] - 36.6)

    # Encode Gender if string
    if "Gender" in df.columns and df["Gender"].dtype == "object":
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0, "M": 1, "F": 0}).fillna(0).astype(int)

    # Drop non-numeric columns
    drop_cols = [c for c in df.columns if df[c].dtype == "object"]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Impute NaN with median
    df = df.fillna(df.median(numeric_only=True))

    n_features = len(df.columns) - 1
    print(f"  Total features: {n_features} (8 raw + 6 engineered)")
    return df


def prepare_data(df, config=None):
    """
    Split into train/test, scale features.
    Returns: X_train, X_test, y_train, y_test, feature_names, scaler
    """
    if config is None:
        config = load_config()

    target = "Risk_Score"
    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols].values.astype(np.float32)
    y = df[target].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["data"]["test_ratio"],
        random_state=config["data"]["random_seed"]
    )

    # Handle NaN/Inf
    for arr in [X_train, X_test]:
        arr[~np.isfinite(arr)] = 0.0

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    print(f"\n  Data Split:")
    print(f"    Train: {X_train_sc.shape[0]} samples")
    print(f"    Test:  {X_test_sc.shape[0]} samples")
    print(f"    Features: {X_train_sc.shape[1]}")

    return X_train_sc, X_test_sc, y_train, y_test, feature_cols, scaler


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, fnames, scaler = prepare_data(df)
    print(f"\nFeatures: {fnames}")
