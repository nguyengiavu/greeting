# VitalSignsAI V2 — Linear Regression Edition

> Predicting Patient Health Risk from Vital Signs Using 6 Linear Regression Variants  
> Kaggle Dataset Compatible | UMC HCMC Graduate Thesis

---

## Results

| Model | R² | Adj R² | MAE | RMSE |
|-------|----|--------|-----|------|
| Simple Linear Regression | 0.2399 | 0.2386 | 0.9151 | 1.1436 |
| Multiple Linear Regression | 0.5715 | 0.5613 | 0.6835 | 0.8586 |
| **Polynomial (deg=2)** | **0.5731** | 0.4673 | **0.6783** | **0.8570** |
| Ridge (L2) | 0.5714 | 0.5612 | 0.6836 | 0.8587 |
| Lasso (L1) | 0.5676 | 0.5573 | 0.6870 | 0.8625 |
| ElasticNet | 0.5686 | 0.5583 | 0.6860 | 0.8615 |

---

## Project Structure

```
vitalsigns_v2/
├── main.py                          # Pipeline orchestrator (run this)
├── config.yaml                      # All hyperparameters
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
├── src/                             # Source code (4 modules)
│   ├── data_loader.py               # Kaggle CSV loader + synthetic generator
│   ├── feature_engineering.py       # 8 raw → 14 features + scaler
│   ├── model_training.py            # 6 LR variants training + evaluation
│   └── visualization.py             # 12 chart generators
│
├── data/                            # Datasets
│   └── vitalsigns_synthetic.csv     # Auto-generated (or place Kaggle CSV here)
│
├── models/                          # Trained models (.pkl)
│   ├── multiple_lr_model.pkl
│   ├── ridge_model.pkl
│   ├── lasso_model.pkl
│   └── elasticnet_model.pkl
│
├── outputs/                         # Results
│   ├── model_comparison.csv         # Metrics table
│   ├── VitalSignsAI_LinearRegression_Slides.pptx  # 10-slide presentation
│   └── 01–12_*.png                  # 12 visualization charts
│
└── docs/                            # Documentation
    ├── ML_REPORT.md                 # Full 6-chapter academic report (with LaTeX math)
    ├── ADVANCED_QA.md               # 20 thesis defense Q&A
    └── GLOSSARY.md                  # Complete glossary (848 lines, all terms/math/algorithms)
```

---

## Quick Start

### Option A: Synthetic Data (no download needed)

```bash
pip install -r requirements.txt
python main.py
```

### Option B: Kaggle Dataset

```bash
# Download from: https://www.kaggle.com/datasets/nasirayub2/human-vital-sign-dataset
# Place CSV in data/ folder
python main.py --data data/human_vital_signs.csv
```

**Runtime: ~17 seconds. CPU only. No GPU needed.**

---

## What Gets Generated

Running `python main.py` produces:

| Output | Location |
|--------|----------|
| 12 PNG charts | `outputs/01–12_*.png` |
| Metrics CSV | `outputs/model_comparison.csv` |
| 4 trained models | `models/*.pkl` |
| Regression equation | Printed in terminal |

---

## 6 Algorithms

1. **Simple LR** — Single best feature (Shock Index), baseline
2. **Multiple LR** — All 14 features, Normal Equation: β = (XᵀX)⁻¹Xᵀy
3. **Polynomial** — Degree-2 expansion (14 → 119 features)
4. **Ridge (L2)** — Shrinks all coefficients: min ‖y−Xβ‖² + α‖β‖²
5. **Lasso (L1)** — Eliminates features: min ‖y−Xβ‖² + α‖β‖₁
6. **ElasticNet** — L1+L2 combined

---

## Documentation

| Document | Content |
|----------|---------|
| `docs/ML_REPORT.md` | 6-chapter report: Problem, Data, EDA, Preprocessing, Models+Loss Functions, Conclusion. All math in LaTeX. |
| `docs/ADVANCED_QA.md` | 20 professional Q&A pairs for thesis defense |
| `docs/GLOSSARY.md` | 848 lines covering every term, formula, algorithm, and command |
| `outputs/*.pptx` | 10-slide presentation with embedded charts |
