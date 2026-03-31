"""
============================================================
Module 3: Model Training & Evaluation
============================================================
Trains 6 Linear Regression variants:

  1. Simple Linear Regression      ŷ = β₀ + β₁x
  2. Multiple Linear Regression    β = (XᵀX)⁻¹Xᵀy
  3. Polynomial Regression         degree-2 feature expansion
  4. Ridge Regression (L2)         min ‖y-Xβ‖² + α‖β‖₂²
  5. Lasso Regression (L1)         min ‖y-Xβ‖² + α‖β‖₁
  6. ElasticNet (L1+L2)            min ‖y-Xβ‖² + α₁‖β‖₁ + α₂‖β‖₂²

Author: VitalSignsAI V2 — UMC HCMC
============================================================
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
import yaml


def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def evaluate(y_true, y_pred, name, n_samples, n_features):
    """Compute all regression metrics."""
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n_samples - 1) / max(n_samples - n_features - 1, 1)
    return {
        "Model": name,
        "R2": round(r2, 4),
        "Adj_R2": round(adj_r2, 4),
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "MSE": round(mean_squared_error(y_true, y_pred), 4),
    }


def train_all_models(X_train, X_test, y_train, y_test, feature_names, config=None):
    """
    Train all 6 models. Returns models dict, metrics list, predictions dict, correlations.
    """
    if config is None:
        config = load_config()

    print("\n" + "=" * 60)
    print("TRAINING 6 LINEAR REGRESSION MODELS")
    print("=" * 60)

    n, p = X_train.shape
    models = {}
    all_metrics = []
    predictions = {}

    # Feature correlations with target
    correlations = {}
    for i, fname in enumerate(feature_names):
        correlations[fname] = abs(np.corrcoef(X_train[:, i], y_train)[0, 1])

    # ── 1. Simple LR ──
    best_feat = max(correlations, key=correlations.get)
    best_idx = list(feature_names).index(best_feat)
    print(f"\n[1/6] Simple LR (feature: {best_feat}, |r|={correlations[best_feat]:.4f})")
    slr = LinearRegression()
    slr.fit(X_train[:, best_idx:best_idx+1], y_train)
    y_pred = slr.predict(X_test[:, best_idx:best_idx+1])
    met = evaluate(y_test, y_pred, "Simple Linear Regression", len(y_test), 1)
    all_metrics.append(met)
    models["simple_lr"] = {"model": slr, "feature": best_feat, "idx": best_idx}
    predictions["Simple Linear Regression"] = y_pred
    print(f"  R²={met['R2']:.4f}  MAE={met['MAE']:.4f}  RMSE={met['RMSE']:.4f}")

    # ── 2. Multiple LR ──
    print(f"\n[2/6] Multiple Linear Regression (all {p} features)")
    mlr = LinearRegression()
    mlr.fit(X_train, y_train)
    y_pred = mlr.predict(X_test)
    met = evaluate(y_test, y_pred, "Multiple Linear Regression", len(y_test), p)
    all_metrics.append(met)
    models["multiple_lr"] = mlr
    predictions["Multiple Linear Regression"] = y_pred
    print(f"  R²={met['R2']:.4f}  MAE={met['MAE']:.4f}  RMSE={met['RMSE']:.4f}")

    # ── 3. Polynomial (degree=2) ──
    cfg_poly = config["models"]["polynomial"]
    poly = PolynomialFeatures(degree=cfg_poly["degree"], include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    p_poly = X_train_poly.shape[1]
    print(f"\n[3/6] Polynomial Regression (degree={cfg_poly['degree']}, {p}→{p_poly} features)")
    plr = LinearRegression()
    plr.fit(X_train_poly, y_train)
    y_pred = plr.predict(X_test_poly)
    met = evaluate(y_test, y_pred, "Polynomial Regression (deg=2)", len(y_test), p_poly)
    all_metrics.append(met)
    models["polynomial"] = {"model": plr, "poly": poly}
    predictions["Polynomial Regression (deg=2)"] = y_pred
    print(f"  R²={met['R2']:.4f}  MAE={met['MAE']:.4f}  RMSE={met['RMSE']:.4f}")

    # ── 4. Ridge (L2) ──
    cfg_ridge = config["models"]["ridge"]
    print(f"\n[4/6] Ridge Regression (α={cfg_ridge['alpha']})")
    ridge = Ridge(alpha=cfg_ridge["alpha"], random_state=42)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_test)
    met = evaluate(y_test, y_pred, "Ridge Regression (L2)", len(y_test), p)
    all_metrics.append(met)
    models["ridge"] = ridge
    predictions["Ridge Regression (L2)"] = y_pred
    print(f"  R²={met['R2']:.4f}  MAE={met['MAE']:.4f}  RMSE={met['RMSE']:.4f}")

    # ── 5. Lasso (L1) ──
    cfg_lasso = config["models"]["lasso"]
    print(f"\n[5/6] Lasso Regression (α={cfg_lasso['alpha']})")
    lasso = Lasso(alpha=cfg_lasso["alpha"], max_iter=cfg_lasso["max_iter"], random_state=42)
    lasso.fit(X_train, y_train)
    y_pred = lasso.predict(X_test)
    met = evaluate(y_test, y_pred, "Lasso Regression (L1)", len(y_test), p)
    all_metrics.append(met)
    models["lasso"] = lasso
    predictions["Lasso Regression (L1)"] = y_pred
    n_zero = sum(abs(c) < 1e-6 for c in lasso.coef_)
    print(f"  R²={met['R2']:.4f}  MAE={met['MAE']:.4f}  Features zeroed: {n_zero}/{p}")

    # ── 6. ElasticNet ──
    cfg_en = config["models"]["elasticnet"]
    print(f"\n[6/6] ElasticNet (α={cfg_en['alpha']}, l1_ratio={cfg_en['l1_ratio']})")
    enet = ElasticNet(alpha=cfg_en["alpha"], l1_ratio=cfg_en["l1_ratio"],
                      max_iter=cfg_en["max_iter"], random_state=42)
    enet.fit(X_train, y_train)
    y_pred = enet.predict(X_test)
    met = evaluate(y_test, y_pred, "ElasticNet (L1+L2)", len(y_test), p)
    all_metrics.append(met)
    models["elasticnet"] = enet
    predictions["ElasticNet (L1+L2)"] = y_pred
    print(f"  R²={met['R2']:.4f}  MAE={met['MAE']:.4f}  RMSE={met['RMSE']:.4f}")

    # ── Save results ──
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    model_dir = Path(__file__).parent.parent / "models"
    model_dir.mkdir(exist_ok=True)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(output_dir / "model_comparison.csv", index=False)

    for key in ["multiple_lr", "ridge", "lasso", "elasticnet"]:
        m = models[key]
        if not isinstance(m, dict):
            joblib.dump(m, model_dir / f"{key}_model.pkl")

    # ── Print summary ──
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(metrics_df[["Model", "R2", "Adj_R2", "MAE", "RMSE"]].to_string(index=False))
    print("=" * 60)
    best = metrics_df.loc[metrics_df["R2"].idxmax()]
    print(f"Best by R²: {best['Model']} ({best['R2']})")

    return models, all_metrics, predictions, correlations
