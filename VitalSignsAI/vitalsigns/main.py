#!/usr/bin/env python3
"""
============================================================
VitalSignsAI V2 — Main Pipeline
============================================================
Patient Risk Prediction Using Linear Regression
University Medical Center Ho Chi Minh City (UMC HCMC)

Pipeline:
  Step 1: Load data (Kaggle CSV or synthetic)
  Step 2: Feature engineering (8 raw → 14 features)
  Step 3: Prepare train/test split + scaling
  Step 4: Train 6 Linear Regression models
  Step 5: Generate 12 visualization charts
  Step 6: Save results

Algorithms:
  1. Simple Linear Regression
  2. Multiple Linear Regression
  3. Polynomial Regression (deg=2)
  4. Ridge Regression (L2)
  5. Lasso Regression (L1)
  6. ElasticNet (L1+L2)

Usage:
  python main.py                           # synthetic data
  python main.py --data data/kaggle.csv    # Kaggle CSV

Author: VitalSignsAI V2 — UMC HCMC
============================================================
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import load_data, load_config
from feature_engineering import engineer_features, prepare_data
from model_training import train_all_models
from visualization import generate_all_charts


def main():
    parser = argparse.ArgumentParser(description="VitalSignsAI V2")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to Kaggle CSV (default: synthetic)")
    args = parser.parse_args()

    start = time.time()

    print("=" * 65)
    print("  VitalSignsAI V2 — Linear Regression Pipeline")
    print("  Patient Risk Prediction from Vital Signs")
    print("  University Medical Center Ho Chi Minh City")
    print("=" * 65)

    config = load_config()

    # Step 1
    print("\nSTEP 1/5: Loading data...")
    print("-" * 40)
    df = load_data(args.data, config)

    # Step 2
    print("\nSTEP 2/5: Feature engineering...")
    print("-" * 40)
    df = engineer_features(df)

    # Step 3
    print("\nSTEP 3/5: Preparing train/test split...")
    print("-" * 40)
    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_data(df, config)

    # Step 4
    print("\nSTEP 4/5: Training models...")
    print("-" * 40)
    models, metrics, predictions, correlations = train_all_models(
        X_train, X_test, y_train, y_test, feature_names, config)

    # Step 5
    print("\nSTEP 5/5: Generating visualizations...")
    print("-" * 40)
    generate_all_charts(df, X_train, X_test, y_train, y_test,
                        feature_names, models, metrics, predictions,
                        scaler, correlations)

    # Summary
    elapsed = time.time() - start
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print(f"  Time: {elapsed:.1f}s | Samples: {len(df)} | Features: {len(feature_names)}")
    print("=" * 65)

    # Print equation
    mlr = models["multiple_lr"]
    print(f"\n  REGRESSION EQUATION:")
    print(f"  Risk_Score = {mlr.intercept_:.4f}", end="")
    for name, coef in zip(feature_names, mlr.coef_):
        sign = "+" if coef >= 0 else "-"
        print(f"\n    {sign} {abs(coef):.4f} × {name}", end="")
    print("\n")

    # Output listing
    out_dir = Path("outputs")
    if out_dir.exists():
        print("  Output files:")
        for f in sorted(out_dir.iterdir()):
            s = f.stat().st_size
            sz = f"{s/1024:.1f} KB" if s > 1024 else f"{s} B"
            print(f"    {f.name:50s} {sz}")


if __name__ == "__main__":
    main()
