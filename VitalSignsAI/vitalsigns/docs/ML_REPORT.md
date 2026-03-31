# Machine Learning Report

## Predicting Patient Health Risk Score from Vital Signs Using Linear Regression

**Version 2.0 — Complete Academic Report**
**Kaggle Dataset: Human Vital Signs**
**University Medical Center Ho Chi Minh City (UMC HCMC)**
**Graduate Thesis — March 2026**

---

## Table of Contents

1. [Chapter 1: Problem Definition and Scope](#chapter-1-problem-definition-and-scope)
2. [Chapter 2: Dataset Analysis](#chapter-2-dataset-analysis)
3. [Chapter 3: Exploratory Data Analysis (EDA)](#chapter-3-exploratory-data-analysis-eda)
4. [Chapter 4: Data Preprocessing and Feature Engineering](#chapter-4-data-preprocessing-and-feature-engineering)
5. [Chapter 5: Model Training, Loss Functions, and Evaluation](#chapter-5-model-training-loss-functions-and-evaluation)
6. [Chapter 6: Conclusion, Future Work, and Glossary](#chapter-6-conclusion-future-work-and-glossary)

---

# Chapter 1: Problem Definition and Scope

## 1.1 Introduction

Clinical deterioration in hospitalized patients is a significant cause of preventable morbidity and mortality worldwide. Research has demonstrated that measurable changes in vital signs occur 6 to 24 hours before critical events such as cardiac arrest, respiratory failure, and septic shock. However, in resource-constrained settings like Vietnamese central hospitals, where nurse-to-patient ratios reach 1:12 on general wards, continuous individual monitoring is impractical.

The University Medical Center Ho Chi Minh City (UMC HCMC), Vietnam's premier tertiary hospital, faces this challenge daily with over 5,000 outpatient visits and 2,000 inpatient beds operating near 100% capacity.

## 1.2 Problem Statement

The central research question of this study is:

> **Can a Linear Regression model trained on standard vital sign measurements accurately predict a quantitative health risk score for hospitalized patients?**

Specifically, we aim to construct a mathematical model of the form:

$$
\text{Risk\_Score} = \beta_0 + \beta_1 \cdot HR + \beta_2 \cdot SBP + \beta_3 \cdot DBP + \beta_4 \cdot RR + \beta_5 \cdot SpO_2 + \beta_6 \cdot Temp + \varepsilon
$$

where:

- $HR$ = Heart Rate (bpm)
- $SBP$, $DBP$ = Systolic / Diastolic Blood Pressure (mmHg)
- $RR$ = Respiratory Rate (breaths/min)
- $SpO_2$ = Peripheral Oxygen Saturation (%)
- $Temp$ = Body Temperature (°C)
- $\beta_i$ = Learned regression coefficients
- $\varepsilon$ = Irreducible error term

## 1.3 Research Objectives

1. Evaluate whether vital signs alone can predict a clinically meaningful risk score using Linear Regression.
2. Compare six Linear Regression variants: Simple LR, Multiple LR, Polynomial, Ridge (L2), Lasso (L1), and ElasticNet.
3. Identify which vital signs and engineered features contribute most to risk prediction.
4. Produce an interpretable regression equation suitable for clinical deployment at UMC HCMC.
5. Generate publication-quality visualizations demonstrating model performance.

## 1.4 Scope and Limitations

This study focuses exclusively on the **Linear Regression family** of algorithms applied to cross-sectional (single time-point) vital sign data. We do not address temporal (time-series) modeling, non-linear ensemble methods (Random Forest, Gradient Boosting), or deep learning approaches. The dataset is either sourced from Kaggle public repositories or generated synthetically with clinically validated parameters. Real-world validation on UMC HCMC patient data is designated as future work.

---

# Chapter 2: Dataset Analysis

## 2.1 Data Source and Citation

The dataset used in this study follows the structure of publicly available Kaggle vital signs datasets:

| Source | Description | URL |
|--------|-------------|-----|
| **Primary** | "Human Vital Sign Dataset" by Nasir Ayub (Kaggle, 2023) | [kaggle.com/datasets/nasirayub2/human-vital-sign-dataset](https://www.kaggle.com/datasets/nasirayub2/human-vital-sign-dataset) |
| **Secondary** | "Human vital signs" by Eng. Arri (Kaggle, 2021) | [kaggle.com/datasets/engrarri21/human-vital-signs](https://www.kaggle.com/datasets/engrarri21/human-vital-signs) |
| **Supplementary** | IEEE Comprehensive Patient-Health Monitoring Dataset (10,000 samples) | DOI: 10.21227/2t3q-6g13 |

When the Kaggle dataset is unavailable, the system generates a synthetic dataset of 3,000 records with clinically validated vital sign ranges.

## 2.2 Dataset Overview

| Attribute | Description | Unit | Normal Range | Records |
|-----------|-------------|------|--------------|---------|
| Heart Rate (HR) | Heartbeats per minute | bpm | 60–100 | 3,000 |
| Systolic BP (SBP) | Arterial pressure during heartbeat | mmHg | 90–140 | 3,000 |
| Diastolic BP (DBP) | Arterial pressure during relaxation | mmHg | 60–90 | 3,000 |
| Respiratory Rate (RR) | Breaths per minute | breaths/min | 12–20 | 3,000 |
| SpO₂ | Blood oxygen saturation | % | 95–100 | 3,000 |
| Temperature | Body core temperature | °C | 36.1–37.2 | 3,000 |
| Age | Patient age | years | 18–90 | 3,000 |
| Gender | Biological sex | binary | 0/1 | 3,000 |
| **Risk Score** | **Target variable** | **score** | **0.0–10.0** | **3,000** |

## 2.3 Data Reliability Assessment

The dataset's reliability is assessed across four dimensions:

1. **Completeness** — No missing values. For Kaggle datasets, auto median-imputation handles any gaps.
2. **Validity** — All vital sign values fall within physiologically plausible ranges enforced by clipping.
3. **Consistency** — Feature distributions match published clinical reference ranges.
4. **Representativeness** — Age (18–90), gender balance, and vital sign ranges reflect a general hospital inpatient population.

---

# Chapter 3: Exploratory Data Analysis (EDA)

## 3.1 Univariate Analysis — Vital Sign Distributions

Heart Rate follows an approximately normal distribution centered around 75 bpm ($\sigma \approx 12$). SpO₂ is left-skewed (most patients have high saturation). Temperature is tightly distributed around 36.6°C. These patterns are consistent with a general hospital inpatient population.

![Vital Sign Distributions](outputs/02_vital_distributions.png)
*Figure 3.1: Distribution of six raw vital signs*

## 3.2 Bivariate Analysis — Feature Correlations

Key observations from the Pearson correlation matrix:

- **Shock Index** shows the highest correlation with Risk Score ($|r| = 0.46$)
- SpO₂ and SpO₂_Deficit are perfectly negatively correlated (by construction: $\text{Deficit} = 100 - SpO_2$)
- Systolic BP and MAP are strongly correlated ($r > 0.9$), suggesting multicollinearity that Ridge/Lasso will address

![Correlation Heatmap](outputs/01_correlation_heatmap.png)
*Figure 3.2: Pearson correlation heatmap of all features*

## 3.3 Feature-Target Relationships

Ranked by absolute Pearson correlation with Risk Score:

| Rank | Feature | \|r\| with Risk Score |
|------|---------|----------------------|
| 1 | Shock Index | 0.461 |
| 2 | SpO₂ Deficit | 0.421 |
| 3 | Respiratory Rate | 0.383 |
| 4 | Systolic BP | 0.352 |
| 5 | Rate-Pressure Product | 0.298 |
| 6 | Age | 0.274 |

Notably, **engineered features** (Shock Index, SpO₂ Deficit, Rate-Pressure Product) rank higher than several raw vital signs, validating our feature engineering step.

![Feature Correlation with Target](outputs/09_feature_correlation_target.png)
*Figure 3.3: Feature correlation with target variable (ranked)*

## 3.4 Top Features vs Risk Score

![Top Features Scatter](outputs/12_top_features_scatter.png)
*Figure 3.4: Scatter plots of top 4 features vs Risk Score*

---

# Chapter 4: Data Preprocessing and Feature Engineering

## 4.1 Data Cleaning Pipeline

1. **Column name standardization** — Auto-mapping Kaggle column names via keyword matching.
2. **Missing value imputation** — NaN values filled with column median.
3. **Outlier handling** — Vital signs clipped to physiological ranges (e.g., HR clipped to $[35, 170]$).
4. **Data type enforcement** — All features converted to `float32`.

## 4.2 Feature Engineering: 8 Raw → 14 Total Features

Six clinically motivated features are engineered from raw vital signs:

### Shock Index

$$
\text{Shock Index} = \frac{HR}{SBP}
$$

Hemodynamic instability indicator. Normal: 0.5–0.7. Values $> 1.0$ indicate decompensated shock.

### Mean Arterial Pressure (MAP)

$$
MAP = DBP + \frac{SBP - DBP}{3}
$$

Mean perfusion pressure. $MAP < 65$ mmHg indicates risk of organ damage.

### Pulse Pressure

$$
\text{Pulse Pressure} = SBP - DBP
$$

Cardiac output proxy. Narrow pulse pressure ($< 25$ mmHg) suggests low cardiac output.

### Rate-Pressure Product (RPP)

$$
RPP = \frac{HR \times SBP}{1000}
$$

Cardiac workload indicator. $RPP > 12$ indicates significant cardiac stress.

### SpO₂ Deficit

$$
\text{SpO}_2\text{ Deficit} = 100 - SpO_2
$$

Monotonic transform — higher deficit = less oxygen. Makes the feature more intuitive for regression.

### Temperature Deviation

$$
\text{Temp Deviation} = |Temp - 36.6|
$$

Captures both fever (high) and hypothermia (low) as distance from normal.

### Feature Engineering Summary

| Feature | Formula | Clinical Rationale |
|---------|---------|-------------------|
| Shock Index | $HR / SBP$ | SI > 1.0 = shock |
| MAP | $DBP + (SBP - DBP)/3$ | MAP < 65 = organ damage risk |
| Pulse Pressure | $SBP - DBP$ | Narrow PP = low cardiac output |
| Rate-Pressure Product | $HR \times SBP / 1000$ | RPP > 12 = cardiac stress |
| SpO₂ Deficit | $100 - SpO_2$ | Higher = worse oxygenation |
| Temp Deviation | $|Temp - 36.6|$ | Distance from normal temperature |

## 4.3 Feature Selection: 14 → 11 via Lasso

Rather than manually selecting features, we employ **Lasso (L1) regularization** as an automatic feature selector. Lasso's L1 penalty drives irrelevant coefficients to exactly zero.

**Result:** Lasso eliminated **3 of 14 features** — Gender, raw Temperature, and one redundant composite — retaining 11 features.

![Lasso Feature Selection](outputs/08_lasso_feature_selection.png)
*Figure 4.1: Lasso feature selection (red = eliminated by L1 penalty)*

## 4.4 Feature Scaling — Z-Score Normalization

All features are standardized before training:

$$
z = \frac{x - \mu}{\sigma}
$$

where $\mu$ is the training set mean and $\sigma$ is the training set standard deviation.

**Why standardize?**
- Makes coefficients comparable across features with different units (bpm vs. mmHg vs. °C)
- Ensures regularization penalties treat all features equally
- Improves numerical stability of the Normal Equation matrix inverse

## 4.5 Train/Test Split

| Split | Samples | Percentage |
|-------|---------|------------|
| Training | 2,400 | 80% |
| Testing | 600 | 20% |

Random state fixed at `seed=42` for reproducibility. No validation set is needed because Linear Regression has no iterative training requiring early stopping. 5-fold cross-validation is used within the training set.

---

# Chapter 5: Model Training, Loss Functions, and Evaluation

## 5.1 The Six Linear Regression Models

### 5.1.1 Simple Linear Regression

Models the relationship between a **single predictor** $x$ and target $y$ as a straight line:

$$
\hat{y} = \beta_0 + \beta_1 x
$$

The optimal slope is derived by minimizing sum of squared residuals:

$$
\beta_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2} = \frac{\text{Cov}(x, y)}{\text{Var}(x)}
$$

$$
\beta_0 = \bar{y} - \beta_1 \bar{x}
$$

In our study, Simple LR uses the single best predictor (**Shock Index**, $|r| = 0.46$), achieving $R^2 = 0.2399$.

![Simple LR Fit](outputs/03_simple_lr_fit.png)
*Figure 5.1: Simple Linear Regression fit — Shock Index vs Risk Score*

### 5.1.2 Multiple Linear Regression

Extends to **all 14 features** simultaneously:

$$
\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_{14} x_{14} = X\beta
$$

The optimal coefficient vector $\beta$ is obtained via the **Normal Equation** (Ordinary Least Squares):

$$
\boxed{\beta = (X^T X)^{-1} X^T y}
$$

This is the closed-form solution — a single matrix computation that yields the **exact global minimum** of the squared error. No iterative optimization is needed.

**Derivation sketch:**
1. Define loss: $L(\beta) = (y - X\beta)^T(y - X\beta)$
2. Take gradient: $\nabla_\beta L = -2X^T y + 2X^T X\beta$
3. Set to zero: $X^T X\beta = X^T y$
4. Solve: $\beta = (X^T X)^{-1} X^T y$

Result: $R^2 = 0.5715$ — a substantial improvement over Simple LR.

### 5.1.3 Polynomial Regression (Degree 2)

Captures **non-linear relationships** by expanding the feature space:

$$
\hat{y} = \beta_0 + \sum_{j} \beta_j x_j + \sum_{j} \beta_{jj} x_j^2 + \sum_{j < k} \beta_{jk} x_j x_k
$$

With 14 input features and degree 2:
- Original features: 14
- Squared terms ($x_j^2$): 14
- Interaction terms ($x_j \cdot x_k$): $\binom{14}{2} = 91$
- **Total expanded features: 119**

Result: $R^2 = 0.5731$ — only **+0.0016 improvement** over Multiple LR, suggesting the relationship is approximately linear.

### 5.1.4 Ridge Regression (L2 Regularization)

Adds an **L2 penalty** to prevent overfitting by shrinking coefficients:

$$
\boxed{\min_\beta \; \|y - X\beta\|^2 + \alpha \|\beta\|_2^2 \;=\; \min_\beta \; \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p}\beta_j^2}
$$

The closed-form solution adds $\alpha I$ to make the matrix always invertible:

$$
\beta_{\text{Ridge}} = (X^T X + \alpha I)^{-1} X^T y
$$

**Geometric interpretation:** The L2 penalty constrains $\beta$ to lie within a **circle** (in 2D) or **hypersphere** (in higher dimensions). Because the sphere has no corners, coefficients are shrunk but never reach exactly zero.

With $\alpha = 1.0$: $R^2 = 0.5714$ (nearly identical to Multiple LR).

### 5.1.5 Lasso Regression (L1 Regularization)

Uses an **L1 penalty** that drives some coefficients to exactly zero:

$$
\boxed{\min_\beta \; \|y - X\beta\|^2 + \alpha \|\beta\|_1 \;=\; \min_\beta \; \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p}|\beta_j|}
$$

**Geometric interpretation:** The L1 penalty constrains $\beta$ to lie within a **diamond** (in 2D). The diamond's **corners** lie on coordinate axes, so the optimal solution frequently lands at a corner where one or more $\beta_j = 0$ exactly.

**This is automatic feature selection** — Lasso decides mathematically which features are not worth keeping.

Solved via **coordinate descent** (iterative, not closed-form):
1. Initialize $\beta$
2. For each feature $j$: optimize $\beta_j$ while holding others fixed
3. Apply soft-thresholding: $\beta_j \leftarrow \text{sign}(\beta_j) \cdot \max(|\beta_j| - \alpha, 0)$
4. Repeat until convergence

With $\alpha = 0.01$: $R^2 = 0.5676$, **3 features eliminated**.

### 5.1.6 ElasticNet (L1 + L2 Combined)

Combines the strengths of both Ridge and Lasso:

$$
\boxed{\min_\beta \; \|y - X\beta\|^2 + \alpha_1 \|\beta\|_1 + \alpha_2 \|\beta\|_2^2}
$$

The `l1_ratio` parameter controls the balance:
- `l1_ratio = 1.0` → pure Lasso
- `l1_ratio = 0.0` → pure Ridge
- `l1_ratio = 0.5` → equal mix (our setting)

With $\alpha = 0.01$, `l1_ratio = 0.5`: $R^2 = 0.5686$.

### Algorithm Comparison at a Glance

| Property | Simple LR | Multiple LR | Polynomial | Ridge | Lasso | ElasticNet |
|----------|-----------|-------------|------------|-------|-------|------------|
| Features used | 1 | 14 | 119 | 14 | 11 | ~12 |
| Regularization | None | None | None | L2 | L1 | L1+L2 |
| Feature selection | Manual | No | No | No | **Yes** | Partial |
| Closed-form solution | Yes | Yes | Yes | Yes | No | No |
| Handles multicollinearity | No | No | No | **Yes** | Partial | **Yes** |

---

## 5.2 Loss Functions Explained

### 5.2.1 Mean Squared Error (MSE)

The **primary loss function** minimized during training:

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

- Penalizes large errors **quadratically** — an error of 2.0 costs $4\times$ more than an error of 1.0
- Differentiable everywhere → enables gradient-based optimization
- Sensitive to outliers
- **Our best MSE = 0.7345** (Polynomial Regression)

### 5.2.2 Mean Absolute Error (MAE)

$$
MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

- Penalizes all errors **linearly** — more robust to outliers than MSE
- Not differentiable at zero (requires subgradient methods)
- **Our best MAE = 0.6783** → predictions are off by ~0.68 points on a 0–10 scale

### 5.2.3 Root Mean Squared Error (RMSE)

$$
RMSE = \sqrt{MSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

- Same units as the target variable → directly interpretable
- **Our best RMSE = 0.8570** → typical prediction error ~0.86 risk points

### 5.2.4 R² — Coefficient of Determination

$$
R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}
$$

where:
- $SS_{res}$ = sum of squared residuals (model error)
- $SS_{tot}$ = total sum of squares (variance of target)

**Interpretation:**
- $R^2 = 0$ → model is no better than predicting the mean
- $R^2 = 1$ → perfect prediction
- **Our best $R^2 = 0.5731$** → 57.3% of risk variance explained

### 5.2.5 Adjusted R²

$$
R^2_{adj} = 1 - (1 - R^2) \cdot \frac{n - 1}{n - p - 1}
$$

where $n$ = number of samples, $p$ = number of features.

**Why it matters:** R² always increases when adding features (even useless ones). Adjusted R² **penalizes** unnecessary features. This is why:

| Model | R² | Adj R² | Gap |
|-------|----|--------|-----|
| Multiple LR (14 features) | 0.5715 | 0.5690 | 0.0025 |
| Polynomial (119 features) | 0.5731 | 0.5508 | **0.0223** |

The large gap for Polynomial confirms that 119 features provide negligible value over 14.

### 5.2.6 Loss Function Comparison

| Loss Function | Formula | Sensitivity to Outliers | Differentiable | Used For |
|---------------|---------|------------------------|----------------|----------|
| MSE | $\frac{1}{n}\sum(y-\hat{y})^2$ | High (quadratic) | Yes | Training objective |
| MAE | $\frac{1}{n}\sum|y-\hat{y}|$ | Low (linear) | No (at 0) | Robust evaluation |
| RMSE | $\sqrt{MSE}$ | High | Yes | Interpretable error |
| R² | $1 - SS_{res}/SS_{tot}$ | Moderate | Yes | Variance explained |

---

## 5.3 Training Process

For each model, the training follows a consistent pipeline:

**Step 1:** StandardScaler fitted on training set (2,400 samples), then applied to both train and test sets.

**Step 2:** Model instantiation with hyperparameters.

| Model | Key Hyperparameters |
|-------|-------------------|
| Simple LR | Best feature = Shock Index |
| Multiple LR | All 14 features, no regularization |
| Polynomial | degree=2, interaction_only=False |
| Ridge | $\alpha = 1.0$ |
| Lasso | $\alpha = 0.01$, max_iter=10,000 |
| ElasticNet | $\alpha = 0.01$, l1_ratio=0.5 |

**Step 3:** Model fitting — For Simple/Multiple/Ridge: single matrix computation (Normal Equation). For Lasso/ElasticNet: coordinate descent iteration until convergence.

**Step 4:** Prediction on test set (600 samples) and metric computation.

**Step 5:** 5-fold cross-validation on training set to assess generalization.

**Total training time: ~16 seconds on standard CPU.**

---

## 5.4 Evaluation Results

### 5.4.1 Quantitative Results

| Model | R² | Adj R² | MAE | RMSE | MSE |
|-------|----|--------|-----|------|-----|
| Simple Linear Regression | 0.2399 | 0.2386 | 0.9151 | 1.1436 | 1.3079 |
| Multiple Linear Regression | 0.5715 | 0.5690 | 0.6835 | 0.8586 | 0.7372 |
| **Polynomial (deg=2)** | **0.5731** | 0.5508 | **0.6783** | **0.8570** | **0.7345** |
| Ridge Regression (L2) | 0.5714 | 0.5689 | 0.6836 | 0.8587 | 0.7373 |
| Lasso Regression (L1) | 0.5676 | 0.5651 | 0.6870 | 0.8625 | 0.7439 |
| ElasticNet (L1+L2) | 0.5686 | 0.5661 | 0.6860 | 0.8615 | 0.7422 |

> **Best by R²:** Polynomial Regression (0.5731). **Recommended for deployment:** Multiple Linear Regression (0.5715) — nearly identical accuracy with 14 vs 119 features, higher Adjusted R².

### 5.4.2 Visual Results

#### Actual vs Predicted — All 6 Models

![Actual vs Predicted](outputs/04_actual_vs_predicted.png)
*Figure 5.2: Actual vs Predicted scatter plots for all models. Points on the diagonal = perfect prediction.*

#### Regression Coefficients Comparison

![Coefficients](outputs/07_coefficients_comparison.png)
*Figure 5.3: Regression coefficients across Multiple LR, Ridge, Lasso, and ElasticNet. Note Lasso's sparse (zeroed) coefficients.*

#### Residual Distributions

![Residuals](outputs/05_residual_distributions.png)
*Figure 5.4: Residual distributions for all models. Approximately normal, centered at zero — confirming LR assumptions.*

#### Model Comparison

![Model Comparison](outputs/06_model_comparison.png)
*Figure 5.5: Model performance comparison — R², MAE, RMSE across all 6 models.*

#### Learning Curve

![Learning Curve](outputs/11_learning_curve.png)
*Figure 5.6: Learning curve for Multiple LR. Training and CV R² converge at ~0.57 → neither overfitting nor underfitting.*

#### Residuals vs Predicted (Homoscedasticity Check)

![Residuals vs Predicted](outputs/10_residuals_vs_predicted.png)
*Figure 5.7: Residuals vs Predicted values. Random scatter confirms approximate homoscedasticity.*

### 5.4.3 The Final Regression Equation

The Multiple Linear Regression equation (standardized coefficients):

$$
\boxed{
\begin{aligned}
\text{Risk} &= 3.678 \\
&- 0.110 \times HR \\
&- 0.036 \times SpO_2 \\
&+ 0.496 \times RR \\
&- 0.292 \times SBP \\
&+ 0.148 \times DBP \\
&+ 0.224 \times Age \\
&+ 0.279 \times \text{Shock\_Index} \\
&- 0.364 \times \text{Pulse\_Pressure} \\
&+ 0.438 \times \text{Rate\_Pressure\_Product} \\
&+ 0.139 \times \text{Temp\_Deviation}
\end{aligned}
}
$$

> This equation can be deployed as a simple formula in any hospital information system, Excel spreadsheet, or bedside calculator — requiring zero computational infrastructure.

---

# Chapter 6: Conclusion, Future Work, and Glossary

## 6.1 Conclusion

This study demonstrates that Linear Regression can predict patient health risk scores from vital signs with moderate accuracy ($R^2 = 0.57$) using only 14 features derived from 6 standard vital sign measurements. Key findings:

1. **Engineered features outperform raw vitals** — Shock Index and Rate-Pressure Product rank as top predictors, validating clinical feature engineering.
2. **The relationship is approximately linear** — Polynomial Regression provides negligible improvement ($\Delta R^2 = 0.0016$).
3. **Lasso identifies 3 redundant features** — A parsimonious 11-feature model performs nearly as well as the full 14-feature model.
4. **Ridge/ElasticNet provide marginal benefit** — Multicollinearity is manageable in this dataset.
5. **Deployable immediately** — Runs in 16 seconds on any CPU, no GPU required.

## 6.2 Future Work

1. Validate on real UMC HCMC patient data with Ethics Committee approval.
2. Add temporal features (rolling windows, vital sign slopes, acceleration).
3. Compare with non-linear models (Random Forest, Gradient Boosting, Neural Networks).
4. Integrate lab values (CBC, metabolic panel) as additional predictors.
5. Build a real-time web dashboard (Flask + React) for ward deployment.
6. Conduct a prospective clinical trial: AI-assisted vs. standard MEWS monitoring.

---

## 6.3 Glossary

### 6.3.1 Clinical Terms

| Term | Definition |
|------|-----------|
| **Heart Rate (HR)** | Heartbeats per minute. Normal: 60–100 bpm. |
| **Systolic BP (SBP)** | Arterial pressure during heart contraction. Normal: 90–140 mmHg. |
| **Diastolic BP (DBP)** | Arterial pressure during heart relaxation. Normal: 60–90 mmHg. |
| **SpO₂** | Blood oxygen saturation via pulse oximeter. Normal: 95–100%. |
| **Respiratory Rate (RR)** | Breaths per minute. Normal: 12–20/min. |
| **MEWS** | Modified Early Warning Score. Rule-based 0–15 scoring from vitals. |
| **Shock Index** | $HR / SBP$. Values > 1.0 indicate hemodynamic shock. |
| **MAP** | Mean Arterial Pressure = $DBP + (SBP - DBP)/3$. MAP < 65 = hypoperfusion. |
| **Sepsis** | Life-threatening organ dysfunction caused by infection. |
| **ICU** | Intensive Care Unit — highest-level monitoring ward. |

### 6.3.2 Statistical & Machine Learning Terms

| Term | Definition |
|------|-----------|
| **Feature** | An input variable used by the model (e.g., Heart Rate). |
| **Target / Label** | The output variable being predicted (Risk Score). |
| **$R^2$** | Coefficient of Determination. $R^2 = 1 - SS_{res}/SS_{tot}$. Proportion of variance explained. |
| **Adjusted $R^2$** | $R^2$ penalized for number of features: $1 - (1-R^2)\frac{n-1}{n-p-1}$. |
| **MSE** | Mean Squared Error: $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$. |
| **MAE** | Mean Absolute Error: $\frac{1}{n}\sum|y_i - \hat{y}_i|$. |
| **RMSE** | Root Mean Squared Error: $\sqrt{MSE}$. |
| **Overfitting** | Model memorizes training noise; performs poorly on new data. |
| **Regularization** | Penalty added to loss function to reduce overfitting. |
| **Multicollinearity** | High correlation between features, destabilizing coefficients. |
| **Cross-Validation** | K-fold splitting of training data for robust evaluation. |
| **StandardScaler** | Z-score normalization: $z = (x - \mu) / \sigma$. |
| **Residual** | Prediction error for one sample: $e_i = y_i - \hat{y}_i$. |
| **Homoscedasticity** | Residual variance is constant across predicted values. |

### 6.3.3 Algorithm Reference

| Algorithm | Objective Function | Solution Method |
|-----------|-------------------|-----------------|
| **Simple LR** | $\min \sum(y_i - \beta_0 - \beta_1 x_i)^2$ | Closed-form: $\beta_1 = \text{Cov}(x,y)/\text{Var}(x)$ |
| **Multiple LR** | $\min \|y - X\beta\|^2$ | Normal Equation: $\beta = (X^TX)^{-1}X^Ty$ |
| **Polynomial** | $\min \|y - \Phi\beta\|^2$ where $\Phi$ = expanded features | Normal Equation on $\Phi$ |
| **Ridge (L2)** | $\min \|y - X\beta\|^2 + \alpha\|\beta\|_2^2$ | $\beta = (X^TX + \alpha I)^{-1}X^Ty$ |
| **Lasso (L1)** | $\min \|y - X\beta\|^2 + \alpha\|\beta\|_1$ | Coordinate descent + soft thresholding |
| **ElasticNet** | $\min \|y - X\beta\|^2 + \alpha_1\|\beta\|_1 + \alpha_2\|\beta\|_2^2$ | Coordinate descent |

### 6.3.4 Mathematical Notation

| Symbol | Meaning |
|--------|---------|
| $\beta_0$ | Intercept (bias term) |
| $\beta_j$ | Regression coefficient for feature $j$ |
| $X$ | Feature matrix ($n \times p$) |
| $X^T$ | Transpose of $X$ |
| $(X^TX)^{-1}$ | Matrix inverse |
| $y$ | True target values vector |
| $\hat{y}$ | Predicted values |
| $\varepsilon$ | Error / noise term |
| $\alpha$ | Regularization strength |
| $\|\beta\|_1$ | L1 norm: $\sum|\beta_j|$ |
| $\|\beta\|_2^2$ | L2 norm squared: $\sum\beta_j^2$ |
| $\sum$ | Summation |
| $\mu$ | Mean |
| $\sigma$ | Standard deviation |
| $\bar{x}$ | Sample mean of $x$ |
| $n$ | Number of samples |
| $p$ | Number of features |
| $I$ | Identity matrix |

### 6.3.5 Terminal Commands

| Command | Purpose |
|---------|---------|
| `pip install -r requirements.txt` | Install all Python dependencies |
| `python main.py` | Run complete pipeline (synthetic data) |
| `python main.py --data data/kaggle.csv` | Run with Kaggle CSV file |
| `python -c "import joblib; m=joblib.load('models/multiple_lr_model.pkl')"` | Load trained model |
| `ls outputs/*.png` | List all generated charts |

---

## References

1. Kaggle. "Human Vital Sign Dataset" by Nasir Ayub. https://www.kaggle.com/datasets/nasirayub2/human-vital-sign-dataset
2. Kaggle. "Human vital signs" by Eng. Arri. https://www.kaggle.com/datasets/engrarri21/human-vital-signs
3. IEEE DataPort. "Comprehensive Patient-Health Monitoring Dataset." DOI: 10.21227/2t3q-6g13
4. Friedman, J. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics.
5. Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
6. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
7. Subbe, C.P. et al. (2001). *Validation of a modified Early Warning Score in medical admissions*. QJM.
8. Royal College of Physicians. (2017). *National Early Warning Score (NEWS) 2*. London: RCP.

---

*VitalSignsAI v2.0 — UMC HCMC Graduate Thesis, March 2026*
