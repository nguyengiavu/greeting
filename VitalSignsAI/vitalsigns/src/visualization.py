"""
============================================================
Module 4: Visualization
============================================================
Generates 12 publication-quality charts:

  01. Correlation Heatmap
  02. Vital Sign Distributions
  03. Simple LR Fit Line
  04. Actual vs Predicted (6 models)
  05. Residual Distributions (6 models)
  06. Model Comparison Bar Chart
  07. Coefficients Comparison
  08. Lasso Feature Selection
  09. Feature-Target Correlation Ranking
  10. Residuals vs Predicted (homoscedasticity)
  11. Learning Curve
  12. Top Features Scatter

Author: VitalSignsAI V2 — UMC HCMC
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve
from sklearn.metrics import r2_score
from pathlib import Path

COLORS = ["#028090", "#02C39A", "#F7931E", "#E53E3E", "#6C63FF", "#1B3A5C"]
OUT = Path(__file__).parent.parent / "outputs"
plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":"#FAFAFA",
    "axes.grid":True,"grid.alpha":0.3,"font.size":11})


def generate_all_charts(df, X_train, X_test, y_train, y_test,
                        feature_names, models, all_metrics,
                        predictions, scaler, correlations):
    OUT.mkdir(exist_ok=True)
    print("\n" + "=" * 60)
    print("GENERATING 12 CHARTS")
    print("=" * 60)

    X_test_sc = scaler.transform(
        scaler.inverse_transform(X_test))  # already scaled, just pass through

    # 1. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, square=True, linewidths=0.5, annot_kws={"size":8})
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    plt.tight_layout(); fig.savefig(OUT/"01_correlation_heatmap.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [01] correlation_heatmap")

    # 2. Vital Distributions
    vitals = [c for c in ["Heart_Rate","SpO2","Temperature","Respiratory_Rate","Systolic_BP","Diastolic_BP"] if c in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, v in enumerate(vitals[:6]):
        ax = axes.flatten()[i]
        ax.hist(df[v], bins=40, color=COLORS[i%len(COLORS)], alpha=0.7, edgecolor="white")
        ax.set_title(v, fontweight="bold"); ax.set_xlabel(v)
    for j in range(len(vitals), 6): axes.flatten()[j].set_visible(False)
    fig.suptitle("Vital Signs Distributions", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout(); fig.savefig(OUT/"02_vital_distributions.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [02] vital_distributions")

    # 3. Simple LR Fit
    slr_info = models["simple_lr"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X_test[:, slr_info["idx"]], y_test, alpha=0.3, s=15, color=COLORS[0], label="Actual")
    xr = np.linspace(X_test[:, slr_info["idx"]].min(), X_test[:, slr_info["idx"]].max(), 100)
    ax.plot(xr, slr_info["model"].predict(xr.reshape(-1,1)), color=COLORS[3], linewidth=2.5,
            label=f"y = {slr_info['model'].coef_[0]:.3f}x + {slr_info['model'].intercept_:.3f}")
    ax.set_xlabel(f"{slr_info['feature']} (standardized)"); ax.set_ylabel("Risk Score")
    ax.set_title(f"Simple LR: {slr_info['feature']} → Risk Score", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout(); fig.savefig(OUT/"03_simple_lr_fit.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [03] simple_lr_fit")

    # 4. Actual vs Predicted (all)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for i, (name, yp) in enumerate(predictions.items()):
        ax = axes.flatten()[i]
        ax.scatter(y_test, yp, alpha=0.25, s=10, color=COLORS[i%len(COLORS)])
        lims = [min(y_test.min(), yp.min())-0.5, max(y_test.max(), yp.max())+0.5]
        ax.plot(lims, lims, "k--", alpha=0.5)
        ax.set_title(f"{name}\nR²={r2_score(y_test,yp):.4f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    fig.suptitle("Actual vs Predicted — All Models", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout(); fig.savefig(OUT/"04_actual_vs_predicted.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [04] actual_vs_predicted")

    # 5. Residual Distributions
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for i, (name, yp) in enumerate(predictions.items()):
        ax = axes.flatten()[i]; res = y_test - yp
        ax.hist(res, bins=40, color=COLORS[i%len(COLORS)], alpha=0.7, edgecolor="white")
        ax.axvline(0, color="k", linestyle="--", alpha=0.5)
        ax.set_title(f"{name}\nμ={res.mean():.3f} σ={res.std():.3f}", fontsize=10, fontweight="bold")
    fig.suptitle("Residual Distributions", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout(); fig.savefig(OUT/"05_residual_distributions.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [05] residual_distributions")

    # 6. Model Comparison
    mdf = pd.DataFrame(all_metrics)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(mdf)); w = 0.2
    for i, m in enumerate(["R2","MAE","RMSE"]):
        vals = mdf[m].values
        disp = vals if m == "R2" else vals / vals.max()
        bars = ax.bar(x + i*w - w, disp, w, label=m, color=COLORS[i], alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(mdf["Model"], fontsize=8, rotation=15, ha="right")
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.legend(); ax.set_ylim(0, 1.3)
    plt.tight_layout(); fig.savefig(OUT/"06_model_comparison.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [06] model_comparison")

    # 7. Coefficients Comparison
    coefs = {}
    for name, key in [("Multiple LR","multiple_lr"),("Ridge","ridge"),("Lasso","lasso"),("ElasticNet","elasticnet")]:
        m = models[key]; coefs[name] = m.coef_ if not isinstance(m, dict) else None
    coefs = {k:v for k,v in coefs.items() if v is not None}
    cdf = pd.DataFrame(coefs, index=feature_names)
    fig, ax = plt.subplots(figsize=(12, 7))
    cdf.plot(kind="barh", ax=ax, width=0.7, edgecolor="white")
    ax.set_xlabel("Coefficient"); ax.axvline(0, color="k", linewidth=0.8)
    ax.set_title("Regression Coefficients Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout(); fig.savefig(OUT/"07_coefficients_comparison.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [07] coefficients_comparison")

    # 8. Lasso Feature Selection
    lasso_c = pd.Series(models["lasso"].coef_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    colors_bar = [COLORS[3] if abs(v)<1e-6 else COLORS[0] for v in lasso_c.values]
    ax.barh(lasso_c.index, lasso_c.values, color=colors_bar, edgecolor="white")
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_title("Lasso Feature Selection (red = eliminated)", fontsize=14, fontweight="bold")
    plt.tight_layout(); fig.savefig(OUT/"08_lasso_feature_selection.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [08] lasso_feature_selection")

    # 9. Feature-Target Correlation
    sc = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([c[0] for c in sc][::-1], [c[1] for c in sc][::-1], color=COLORS[0], alpha=0.8, edgecolor="white")
    ax.set_xlabel("|Pearson r| with Risk Score")
    ax.set_title("Feature Correlation with Target", fontsize=14, fontweight="bold")
    plt.tight_layout(); fig.savefig(OUT/"09_feature_target_correlation.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [09] feature_target_correlation")

    # 10. Residuals vs Predicted
    yp_mlr = predictions["Multiple Linear Regression"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(yp_mlr, y_test - yp_mlr, alpha=0.25, s=10, color=COLORS[0])
    ax.axhline(0, color="k", linestyle="--")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Residual")
    ax.set_title("Residuals vs Predicted (Homoscedasticity Check)", fontsize=14, fontweight="bold")
    plt.tight_layout(); fig.savefig(OUT/"10_residuals_vs_predicted.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [10] residuals_vs_predicted")

    # 11. Learning Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    train_sizes, tr_scores, val_scores = learning_curve(
        LinearRegression(), X_train, y_train, cv=5, scoring="r2",
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1)
    ax.plot(train_sizes, tr_scores.mean(axis=1), "o-", color=COLORS[0], linewidth=2, label="Training R²")
    ax.plot(train_sizes, val_scores.mean(axis=1), "o-", color=COLORS[3], linewidth=2, label="Cross-Val R²")
    ax.fill_between(train_sizes, tr_scores.mean(1)-tr_scores.std(1), tr_scores.mean(1)+tr_scores.std(1), alpha=0.1, color=COLORS[0])
    ax.fill_between(train_sizes, val_scores.mean(1)-val_scores.std(1), val_scores.mean(1)+val_scores.std(1), alpha=0.1, color=COLORS[3])
    ax.set_xlabel("Training Set Size"); ax.set_ylabel("R² Score")
    ax.set_title("Learning Curve — Multiple Linear Regression", fontsize=14, fontweight="bold"); ax.legend()
    plt.tight_layout(); fig.savefig(OUT/"11_learning_curve.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [11] learning_curve")

    # 12. Top Features Scatter
    top4 = [c[0] for c in sc[:4]]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, feat in enumerate(top4):
        ax = axes.flatten()[i]
        ax.scatter(df[feat], df["Risk_Score"], c=df["Risk_Score"], cmap="RdYlGn_r", alpha=0.3, s=10)
        ax.set_xlabel(feat); ax.set_ylabel("Risk Score")
        ax.set_title(f"{feat} vs Risk Score", fontweight="bold")
    fig.suptitle("Top 4 Features vs Risk Score", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout(); fig.savefig(OUT/"12_top_features_scatter.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [12] top_features_scatter")

    print(f"\nAll 12 charts saved to {OUT}/")
