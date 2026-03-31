# VitalSignsAI (Linear Regression) — Advanced Q&A

## Professional Review Questions & Answers for Thesis Defense

---

## Section 1: Why Linear Regression?

### Q1: Why choose Linear Regression when more powerful algorithms exist?

Linear Regression is the gold standard starting point for any regression problem for three reasons: (1) **Interpretability** — the regression equation directly shows how each vital sign contributes to risk (e.g., "each 1-unit increase in Respiratory Rate increases Risk Score by 0.496"). Clinicians can understand and trust this. (2) **Baseline requirement** — you cannot claim a complex model (e.g., Random Forest, Neural Network) is necessary without first showing that a simpler model is inadequate. (3) **Deployment simplicity** — the final model is just a formula: `Risk = 3.678 - 0.110×HR + 0.496×RR + ...`, which can be computed on a calculator or embedded in any system with zero latency.

### Q2: Your R² is 0.57. Is that good enough for clinical use?

An R² of 0.57 means the model explains 57% of the variance in risk scores. In clinical contexts, this is a reasonable result for vital-signs-only prediction because: (1) We are using only 6 raw vital signs — no lab results, no imaging, no clinical history. (2) Patient risk is inherently noisy — two patients with identical vital signs may have different outcomes due to unmeasured factors (comorbidities, medications, genetics). (3) The remaining 43% unexplained variance represents an opportunity: adding lab values, temporal features, or clinical notes could improve it significantly. For a screening tool (flagging high-risk patients for closer monitoring), 57% explanatory power is useful and better than no prediction.

### Q3: How does this compare to the MEWS scoring system?

MEWS assigns integer scores (0–3) per vital sign and sums them. Our Multiple Linear Regression improves on MEWS in three ways: (1) **Continuous coefficients** — instead of discrete 0/1/2/3 bins, LR assigns precise weights (e.g., Respiratory Rate weight = 0.496 vs. MEWS weight of 0 or 1). (2) **Cross-vital features** — Shock Index (HR/SBP) captures hemodynamic interactions that MEWS ignores. (3) **Optimized weights** — MEWS uses clinician-assigned weights; LR optimizes weights from data to minimize prediction error.

---

## Section 2: The Mathematics

### Q4: Explain the Normal Equation β = (XᵀX)⁻¹Xᵀy in plain language.

The Normal Equation is the closed-form solution for finding the best-fit line in multiple dimensions. In plain language: we want to find the set of weights (β) that minimizes the total squared error between our predictions and the actual values. Mathematically, we take the derivative of the squared error, set it to zero, and solve. The result is β = (XᵀX)⁻¹Xᵀy, where Xᵀ is the transpose of the feature matrix, (XᵀX)⁻¹ is the matrix inverse, and y is the target vector. This gives us the exact optimal weights in one computation — no iterative optimization needed. The limitation is that XᵀX must be invertible (which fails when features are perfectly collinear).

### Q5: What is the difference between R² and Adjusted R²?

R² always increases (or stays the same) when you add more features, even if those features are random noise. Adjusted R² penalizes the addition of useless features. The formula is:

`Adjusted R² = 1 - (1 - R²) × (n - 1) / (n - p - 1)`

where n = sample count, p = feature count. In our Polynomial Regression: R² = 0.5731 but Adj R² = 0.5508 — the penalty reflects that expanding to 119 polynomial features provides marginal improvement over 14 features. In contrast, Multiple LR has R² = 0.5715 and Adj R² = 0.5690 — a much smaller gap, confirming that all 14 features are genuinely useful.

### Q6: What does the Lasso (L1) penalty actually do mathematically?

Lasso minimizes: `||y - Xβ||² + α × Σ|βᵢ|`. The L1 penalty (absolute values) creates a diamond-shaped constraint region in parameter space. Because of the diamond's corners, the optimal solution often lies at a corner where one or more βᵢ = 0 exactly. This is automatic feature selection — Lasso decides that some features don't contribute enough to justify their complexity. In our results, Lasso zeroed 3 out of 14 features, telling us those 3 features (Gender, Temperature raw value, and one composite) are redundant given the other features.

### Q7: Why does Ridge (L2) NOT zero out coefficients like Lasso?

Ridge minimizes: `||y - Xβ||² + α × Σβᵢ²`. The L2 penalty (squared values) creates a circular constraint region. Because a circle has no corners, the optimal solution never lands exactly at zero for any coefficient — it shrinks all coefficients toward zero proportionally but never reaches zero. This is why Ridge's R² (0.5714) is almost identical to Multiple LR (0.5715) — it keeps all features but slightly dampens their magnitudes.

### Q8: Explain the concept of multicollinearity and how it affects our model.

Multicollinearity occurs when two or more features are highly correlated (e.g., Systolic_BP and MAP are correlated because MAP is computed from SBP). This causes problems for ordinary Linear Regression: (1) Coefficient estimates become unstable — small changes in data cause large swings in β values. (2) Coefficient signs may flip (e.g., a feature known to increase risk gets a negative coefficient). Ridge and Lasso address this — Ridge stabilizes coefficients, Lasso eliminates redundant ones. This is why the coefficients comparison chart shows similar magnitudes for Ridge/Lasso but very different magnitudes for vanilla Multiple LR on correlated features.

---

## Section 3: Features & Data

### Q9: Why is Shock Index the best single-feature predictor?

Shock Index (SI = HR / SBP) has the highest correlation with Risk Score (|r| = 0.46) because it captures two critical deterioration signals simultaneously: (1) Rising heart rate (the body's compensatory response to stress) AND (2) Falling blood pressure (the direct consequence of cardiovascular failure). Neither HR nor SBP alone captures this relationship — a patient with HR=100 and SBP=120 (SI=0.83, borderline) looks different from HR=100 and SBP=80 (SI=1.25, dangerous), even though the HR is identical. This is why feature engineering matters.

### Q10: Why did you standardize features before training?

StandardScaler transforms each feature to have mean=0 and std=1. This is essential for: (1) **Coefficient interpretability** — after scaling, a coefficient of 0.496 for Respiratory Rate means "a 1-standard-deviation increase in RR increases risk by 0.496," making coefficients directly comparable across features with different units (bpm vs. mmHg vs. °C). (2) **Regularization fairness** — Ridge and Lasso penalize coefficient magnitudes. Without scaling, features with large ranges (SBP: 60–200) would have small coefficients that get under-penalized, while features with small ranges (Temperature: 34–41) would have large coefficients that get over-penalized. (3) **Numerical stability** — prevents the Normal Equation's matrix inverse from having condition number issues.

### Q11: How would you use a real Kaggle dataset instead of synthetic data?

Download the CSV from Kaggle (e.g., "Human Vital Sign Dataset" by nasirayub2), place it in the `data/` folder, and run: `python main.py --data data/human_vital_signs.csv`. The code auto-detects column names by matching keywords (heart, rate, spo2, temp, etc.) and standardizes them. If the dataset lacks a target variable (Risk_Score), the code automatically computes one using a MEWS-like formula from the available vital signs. No code changes needed.

---

## Section 4: Model Evaluation

### Q12: What do the residual plots tell us about model quality?

The residual plot (Chart 10: Residuals vs Predicted) reveals: (1) **Random scatter around zero** = good — our model's assumptions are met. (2) **Funnel shape** (residuals increase with predicted value) = heteroscedasticity — the model is worse at predicting high-risk patients. (3) **Curved pattern** = non-linearity that the model is missing. Our residual plot shows approximately random scatter, suggesting the linear assumption is reasonable for this data.

### Q13: What does the Learning Curve chart tell us?

The learning curve (Chart 11) plots Training R² and Cross-Validation R² as the training set grows from 10% to 100%. Key patterns: (1) If both curves converge at a high value → model is well-fit. (2) If training R² is high but CV R² is low → overfitting (model memorizes training data). (3) If both curves are low → underfitting (model is too simple). (4) If the gap between curves is large → more data would help. Our learning curve shows both curves converging around R²≈0.57, indicating the model is neither overfitting nor underfitting — it has reached its capacity. Improving performance requires more features (not more data).

### Q14: Why is MAPE extremely high in the results table?

MAPE (Mean Absolute Percentage Error) divides each error by the actual value: `MAPE = mean(|actual - predicted| / |actual|)`. When actual Risk Scores are near zero (e.g., 0.1), even a small absolute error (e.g., 0.5) produces a percentage error of 500%. Our dataset has many near-zero risk scores, causing MAPE to explode. For this reason, MAE and RMSE are more appropriate metrics for our problem. MAPE is useful when values are always positive and far from zero (e.g., stock prices, revenue).

---

## Section 5: Clinical Deployment

### Q15: How would a nurse actually use this model?

Deployment scenario: (1) Nurse takes vital signs (HR, BP, RR, SpO2, Temp) — as they already do every 4 hours. (2) Values are entered into the HIS (Hospital Information System). (3) The model automatically computes Risk Score using the regression equation. (4) Dashboard displays a color-coded alert: Green (0–3), Yellow (3–5), Orange (5–7), Red (7–10). (5) Nurse reviews orange/red patients first. The entire computation is just one formula — it adds zero wait time.

### Q16: What is the advantage of Linear Regression over black-box models for clinicians?

Clinicians are legally and ethically responsible for patient care decisions. When a model predicts "high risk," a doctor needs to understand WHY to take appropriate action. Linear Regression provides: "Risk is high because Respiratory Rate is elevated (contributing +1.2) and SpO2 is low (contributing +0.8)." A neural network or ensemble model just says "high risk" without explanation. In Vietnam where AI literacy among medical staff is still developing, interpretability is not just a convenience — it's a prerequisite for adoption.

---

## Section 6: Statistical Rigor

### Q17: What assumptions does Linear Regression make, and are they met?

Four key assumptions: (1) **Linearity** — relationship between features and target is linear. Partially met; Polynomial Regression's marginal improvement (R²: 0.5715 → 0.5731) suggests near-linear relationships. (2) **Independence** — residuals are independent. Met; our data points are independent patients. (3) **Homoscedasticity** — residual variance is constant. Approximately met; residual plot shows roughly uniform spread. (4) **Normality of residuals** — residuals are normally distributed. Approximately met; residual histograms are roughly bell-shaped with near-zero mean.

### Q18: Why is the 80/20 train/test split appropriate?

With 3,000 records, an 80/20 split gives 2,400 training and 600 test samples. Rules of thumb: (1) Training set needs at least 10–20 samples per feature. We have 2,400/14 = 171 samples per feature — well above the threshold. (2) Test set needs enough samples for stable metric estimates. With 600 samples, our R² estimate has a standard error of approximately ±0.03 — acceptable for thesis work. For very small datasets (<500), k-fold cross-validation would be more appropriate.

### Q19: What would you do if a reviewer says R²=0.57 is too low?

Three responses: (1) **Context matters**: Using ONLY vital signs (no labs, no history), 57% is informative. Published vital-signs-only models typically achieve R² = 0.3–0.6. (2) **Clinical utility**: Even R²=0.57 identifies the top 20% highest-risk patients with 80%+ accuracy — useful for triage prioritization. (3) **Path to improvement**: The thesis clearly identifies next steps — add temporal features (rolling windows, slopes), add lab values (if available), or use non-linear models (Random Forest, Gradient Boosting). The current work establishes the baseline and methodology that makes these extensions straightforward.

### Q20: How do you ensure the model generalizes beyond this specific dataset?

Three safeguards: (1) **Hold-out test set**: The model never sees the 600 test samples during training. Test R² represents performance on "new patients." (2) **Cross-validation**: The learning curve uses 5-fold CV, confirming consistent performance across different data subsets. (3) **Regularization**: Ridge, Lasso, and ElasticNet prevent overfitting to training noise, ensuring coefficients generalize. For real deployment, external validation on a different hospital's dataset would be the gold standard.

---

*Prepared for thesis defense — UMC HCMC, March 2026.*
