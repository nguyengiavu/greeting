# VitalSignsAI V2 — Probability, Statistics & ML Mathematics

## A Master's Student Complete Learning Guide

> This document explains **every mathematical concept** in the VitalSignsAI project
> from first principles. Written for a master's student in Probability & Statistics
> who wants to understand **WHY** each formula works, not just **WHAT** it is.

---

## Table of Contents

1. [Part A: Probability & Statistics Foundations](#part-a-probability--statistics-foundations)
2. [Part B: Why Linear Regression Works (The Math)](#part-b-why-linear-regression-works-the-math)
3. [Part C: Loss Functions — Why MSE is the Best Default](#part-c-loss-functions--why-mse-is-the-best-default)
4. [Part D: Regularization — The Math Behind Ridge, Lasso, ElasticNet](#part-d-regularization--the-math-behind-ridge-lasso-elasticnet)
5. [Part E: Feature Selection — How We Know Which Features Matter](#part-e-feature-selection--how-we-know-which-features-matter)
6. [Part F: Evaluation Metrics — What R² Really Means](#part-f-evaluation-metrics--what-r-really-means)
7. [Part G: 80 Interview Q&A (Interviewer Style)](#part-g-80-interview-qa)

---

# Part A: Probability & Statistics Foundations

## A.1 Random Variables and Distributions

In our project, each vital sign is a **random variable**. When we measure a patient's heart rate, we don't get a fixed number — we get a value drawn from a probability distribution.

### Why Heart Rate is Normally Distributed

If you measure heart rate from 3,000 patients, the values cluster around a center (≈75 bpm) with a bell-shaped spread. This happens because of the **Central Limit Theorem (CLT)**:

> Heart rate is influenced by many small independent factors (age, fitness, stress, genetics, medication, temperature...). When many independent factors add together, their sum converges to a Normal distribution regardless of the individual factor distributions.

$$
HR \sim \mathcal{N}(\mu, \sigma^2) \quad \text{where } \mu \approx 75, \; \sigma \approx 12
$$

**The probability density function (PDF) of the Normal distribution:**

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

**What each part means:**
- $\mu$ = mean (center of the bell) = 75 bpm in our data
- $\sigma$ = standard deviation (width of the bell) = 12 bpm
- $\frac{1}{\sigma\sqrt{2\pi}}$ = normalizing constant (ensures total area = 1)
- $\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ = the bell shape itself

**Key property for our project:** ~68% of patients have HR within $[\mu - \sigma, \mu + \sigma]$ = [63, 87] bpm. Patients outside $[\mu - 2\sigma, \mu + 2\sigma]$ = [51, 99] are unusual and may be deteriorating.

## A.2 Expected Value (Mean)

The **expected value** $E[X]$ is the theoretical average — the value you'd get if you could measure infinitely many patients:

$$
E[X] = \mu = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

**In our project:** $E[HR] = \bar{HR} = \frac{1}{3000}\sum_{i=1}^{3000} HR_i \approx 75.2$ bpm

This is the sample mean $\bar{x}$, which estimates the population mean $\mu$.

## A.3 Variance and Standard Deviation

**Variance** measures how spread out the data is:

$$
\text{Var}(X) = \sigma^2 = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2
$$

**Why $n-1$ instead of $n$?** This is called **Bessel's correction**. When we compute $\bar{x}$ from the sample, we "use up" one degree of freedom. Dividing by $n$ would systematically underestimate the true population variance. Dividing by $n-1$ gives an **unbiased estimator**:

$$
E\left[\frac{1}{n-1}\sum(x_i - \bar{x})^2\right] = \sigma^2 \quad \text{(unbiased)}
$$

$$
E\left[\frac{1}{n}\sum(x_i - \bar{x})^2\right] = \frac{n-1}{n}\sigma^2 \quad \text{(biased — too small)}
$$

**Standard deviation** is the square root of variance:

$$
\sigma = \sqrt{\text{Var}(X)}
$$

**In our project:** $\sigma_{HR} \approx 12$ bpm means most heart rates are within ±12 bpm of the mean.

## A.4 Covariance — How Two Variables Move Together

**Covariance** measures whether two variables increase/decrease together:

$$
\text{Cov}(X, Y) = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})
$$

**Interpretation:**
- $\text{Cov} > 0$: When X increases, Y tends to increase (e.g., Age and Systolic BP)
- $\text{Cov} < 0$: When X increases, Y tends to decrease (e.g., SpO₂ and Risk Score)
- $\text{Cov} = 0$: No linear relationship

**Problem:** Covariance depends on the scale of X and Y. If we measure BP in mmHg vs. kPa, we get different covariances. This is why we need correlation.

## A.5 Pearson Correlation Coefficient

**Correlation** is standardized covariance — always between -1 and +1:

$$
r_{XY} = \frac{\text{Cov}(X, Y)}{\sigma_X \cdot \sigma_Y} = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}
$$

**Interpretation:**
- $r = +1$: Perfect positive linear relationship
- $r = -1$: Perfect negative linear relationship
- $r = 0$: No linear relationship (but could have non-linear relationship!)
- $|r| > 0.7$: Strong correlation
- $0.3 < |r| < 0.7$: Moderate correlation
- $|r| < 0.3$: Weak correlation

**In our project:** Shock Index has $|r| = 0.46$ with Risk Score — the highest among all features. This is a **moderate** correlation, which is actually typical in healthcare (human biology is complex and noisy).

**Important statistical note:** Correlation does NOT imply causation. A high correlation between Shock Index and Risk Score means they move together, but it doesn't prove that changing Shock Index causes the risk to change.

## A.6 The Z-Score (Standard Score)

Z-score tells you **how many standard deviations** a value is from the mean:

$$
z = \frac{x - \mu}{\sigma}
$$

**Example:** Patient with HR = 110 bpm, where $\mu = 75$, $\sigma = 12$:

$$
z = \frac{110 - 75}{12} = 2.92
$$

This patient's heart rate is 2.92 standard deviations above the mean — in the top ~0.2% of the distribution. This is clinically concerning.

**Why we standardize in our project:** StandardScaler transforms every feature to have $\mu = 0$ and $\sigma = 1$. This means:
1. A coefficient of 0.496 for Respiratory Rate means "a 1-standard-deviation increase in RR increases risk by 0.496"
2. We can directly compare coefficients across features (otherwise, a coefficient for HR in bpm and Temperature in °C would be incomparable)

---

# Part B: Why Linear Regression Works (The Math)

## B.1 The Model Assumption

Linear Regression assumes the target $y$ is a linear function of features $x$ plus random noise:

$$
y_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \cdots + \beta_p x_{ip} + \varepsilon_i
$$

In matrix form:

$$
\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}
$$

where:
- $\mathbf{y}$ is the $n \times 1$ target vector (3,000 risk scores)
- $\mathbf{X}$ is the $n \times (p+1)$ design matrix (3,000 patients × 15 columns including intercept)
- $\boldsymbol{\beta}$ is the $(p+1) \times 1$ coefficient vector (what we want to find)
- $\boldsymbol{\varepsilon}$ is the $n \times 1$ error vector (irreducible noise)

**Key assumptions:**
1. **Linearity:** $E[y|X] = X\beta$ (the true relationship is linear)
2. **Independence:** $\varepsilon_i$ are independent of each other
3. **Homoscedasticity:** $\text{Var}(\varepsilon_i) = \sigma^2$ for all $i$ (constant variance)
4. **Normality:** $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ (errors are normally distributed)

## B.2 Deriving the Normal Equation (OLS)

**Goal:** Find $\boldsymbol{\beta}$ that minimizes the sum of squared residuals (SSR):

$$
L(\boldsymbol{\beta}) = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
$$

**Step 1: Expand the matrix product**

$$
L = \mathbf{y}^T\mathbf{y} - 2\boldsymbol{\beta}^T\mathbf{X}^T\mathbf{y} + \boldsymbol{\beta}^T\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}
$$

**Step 2: Take the gradient with respect to $\boldsymbol{\beta}$**

Using matrix calculus rules:
- $\frac{\partial}{\partial \boldsymbol{\beta}}(\boldsymbol{\beta}^T\mathbf{a}) = \mathbf{a}$
- $\frac{\partial}{\partial \boldsymbol{\beta}}(\boldsymbol{\beta}^T\mathbf{A}\boldsymbol{\beta}) = 2\mathbf{A}\boldsymbol{\beta}$ (when $\mathbf{A}$ is symmetric)

$$
\frac{\partial L}{\partial \boldsymbol{\beta}} = -2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}
$$

**Step 3: Set gradient to zero and solve**

$$
-2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{0}
$$

$$
\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{X}^T\mathbf{y}
$$

$$
\boxed{\boldsymbol{\beta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}}
$$

This is the **Normal Equation** — the closed-form OLS (Ordinary Least Squares) solution.

**Why is this the MINIMUM and not a maximum?** Because the Hessian (second derivative matrix) is:

$$
\frac{\partial^2 L}{\partial \boldsymbol{\beta}^2} = 2\mathbf{X}^T\mathbf{X}
$$

$\mathbf{X}^T\mathbf{X}$ is **positive semi-definite** (all eigenvalues ≥ 0), so the critical point is indeed a minimum.

## B.3 Why OLS is the Best (Gauss-Markov Theorem)

The **Gauss-Markov Theorem** states that among all **linear unbiased estimators**, OLS has the **smallest variance**. In other words, OLS is BLUE:

- **B**est (smallest variance)
- **L**inear (linear function of y)
- **U**nbiased ($E[\hat{\beta}] = \beta_{true}$)
- **E**stimator

This means no other linear method can beat OLS in terms of estimation accuracy (under the assumptions). Ridge and Lasso intentionally introduce **bias** to reduce variance (bias-variance tradeoff) — they sacrifice unbiasedness for better prediction on new data.

## B.4 Simple Linear Regression — Deriving the Slope

For one feature $x$ and target $y$, the slope formula can be derived directly:

$$
\beta_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2} = \frac{\text{Cov}(X,Y)}{\text{Var}(X)} = r_{XY} \cdot \frac{\sigma_Y}{\sigma_X}
$$

**This reveals a beautiful relationship:** The slope equals the correlation times the ratio of standard deviations. If $X$ and $Y$ are both standardized (z-scores), then $\sigma_X = \sigma_Y = 1$ and $\beta_1 = r_{XY}$.

**In our project:** For Shock Index → Risk Score:
- $r = 0.46$, $\sigma_{Risk} \approx 1.31$, $\sigma_{SI} \approx 0.12$
- $\beta_1 = 0.46 \times \frac{1.31}{0.12} = 5.02$ (unstandardized)
- After standardization: $\beta_1 = 0.46$ (equals the correlation directly)

---

# Part C: Loss Functions — Why MSE is the Best Default

## C.1 What is a Loss Function?

A **loss function** $L(\hat{y}, y)$ measures how bad a prediction $\hat{y}$ is compared to the true value $y$. The model's training objective is to minimize the average loss across all samples.

## C.2 Mean Squared Error (MSE)

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

### Why MSE is the Default Choice — 5 Mathematical Reasons

**Reason 1: Connection to Maximum Likelihood Estimation (MLE)**

If errors are normally distributed ($\varepsilon \sim \mathcal{N}(0, \sigma^2)$), then minimizing MSE is equivalent to **maximizing the likelihood function**:

$$
\mathcal{L}(\beta) = \prod_{i=1}^{n} \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(y_i - X_i\beta)^2}{2\sigma^2}\right)
$$

Taking the log:

$$
\log \mathcal{L} = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(y_i - X_i\beta)^2
$$

Maximizing $\log \mathcal{L}$ is equivalent to minimizing $\sum(y_i - X_i\beta)^2$ = MSE × n.

**This is profound:** If you believe errors are normally distributed (which our residual plots confirm), then MSE is the **statistically optimal** loss function.

**Reason 2: Differentiable everywhere**

$$
\frac{\partial}{\partial \hat{y}} (y - \hat{y})^2 = -2(y - \hat{y})
$$

This gradient is smooth and continuous — gradient descent works perfectly. MAE has a discontinuity at zero ($|x|$ is not differentiable at $x=0$).

**Reason 3: Closed-form solution exists**

MSE is the only common loss function that gives a closed-form solution (the Normal Equation). With MAE, you must use iterative optimization.

**Reason 4: Penalizes large errors more heavily**

An error of 3.0 costs $3^2 = 9$, while an error of 1.0 costs $1^2 = 1$. This is desirable in healthcare: missing a critically ill patient (large error) should be penalized much more than slightly misjudging a stable patient (small error).

**Reason 5: Variance decomposition**

MSE decomposes into bias² + variance + irreducible noise:

$$
E[\text{MSE}] = \text{Bias}^2(\hat{y}) + \text{Var}(\hat{y}) + \sigma^2_\varepsilon
$$

This is the **bias-variance tradeoff** — the foundation of all model selection.

## C.3 When MSE is NOT the Best Choice

| Situation | Better Loss Function | Why |
|-----------|---------------------|-----|
| Many outliers | MAE: $\frac{1}{n}\sum|y_i - \hat{y}_i|$ | MAE penalizes outliers linearly, not quadratically |
| Errors are not Normal | Huber Loss | Hybrid: MSE for small errors, MAE for large errors |
| Relative errors matter | MAPE: $\frac{1}{n}\sum\frac{|y_i-\hat{y}_i|}{|y_i|}$ | Treats 10% error the same at any scale |
| Asymmetric costs | Quantile Loss | Different penalties for over- vs under-prediction |

**In our project:** Our residual distributions are approximately normal and centered at zero → MSE is appropriate. We report MAE alongside MSE for robustness.

## C.4 Comparison Table — All Loss Functions in Our Project

| Loss | Formula | Gradient | Sensitive to Outliers? | Closed-form? |
|------|---------|----------|----------------------|--------------|
| **MSE** | $\frac{1}{n}\sum(y-\hat{y})^2$ | $-\frac{2}{n}\sum(y-\hat{y})$ | Yes (quadratic) | **Yes** |
| **MAE** | $\frac{1}{n}\sum|y-\hat{y}|$ | $-\frac{1}{n}\sum\text{sign}(y-\hat{y})$ | No (linear) | No |
| **RMSE** | $\sqrt{MSE}$ | Same direction as MSE | Yes | Yes |
| **Huber** | MSE if $|e|<\delta$, MAE otherwise | Smooth transition | Moderate | No |

---

# Part D: Regularization — The Math Behind Ridge, Lasso, ElasticNet

## D.1 Why Do We Need Regularization?

**The overfitting problem:** With many features, OLS can find coefficients that perfectly fit the training data (including its noise) but perform terribly on new data. Regularization adds a penalty for large coefficients, forcing the model to be simpler.

**Mathematical framing — the bias-variance tradeoff:**

$$
\text{Expected Test Error} = \underbrace{\text{Bias}^2(\hat{y})}_{\text{too simple}} + \underbrace{\text{Var}(\hat{y})}_{\text{too complex}} + \underbrace{\sigma^2}_{\text{irreducible}}
$$

- OLS: zero bias, high variance (especially with multicollinear features)
- Ridge/Lasso: introduces small bias, greatly reduces variance
- Net effect: lower total error on new data

## D.2 Ridge Regression (L2) — Full Derivation

**Objective:**

$$
L_{\text{Ridge}} = \underbrace{\sum_{i=1}^{n}(y_i - X_i\beta)^2}_{\text{fit the data}} + \underbrace{\alpha \sum_{j=1}^{p}\beta_j^2}_{\text{keep coefficients small}}
$$

**Derivation:**

$$
L = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) + \alpha\boldsymbol{\beta}^T\boldsymbol{\beta}
$$

$$
\frac{\partial L}{\partial \boldsymbol{\beta}} = -2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} + 2\alpha\boldsymbol{\beta} = 0
$$

$$
(\mathbf{X}^T\mathbf{X} + \alpha\mathbf{I})\boldsymbol{\beta} = \mathbf{X}^T\mathbf{y}
$$

$$
\boxed{\boldsymbol{\beta}_{\text{Ridge}} = (\mathbf{X}^T\mathbf{X} + \alpha\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}}
$$

**Key insight:** Adding $\alpha\mathbf{I}$ to $\mathbf{X}^T\mathbf{X}$ does two things:
1. Makes the matrix **always invertible** (even if features are perfectly correlated)
2. **Shrinks eigenvalues** — the directions in feature space with small variance get penalized most

**Geometric interpretation:** Imagine feature space. OLS finds the point that minimizes squared error — this point could be far from the origin. Ridge constrains $\beta$ to lie within a **sphere** of radius determined by $\alpha$:

$$
\sum_{j=1}^{p}\beta_j^2 \leq t
$$

Smaller $t$ (larger $\alpha$) → tighter sphere → smaller coefficients.

## D.3 Lasso Regression (L1) — Why It Zeros Out Features

**Objective:**

$$
L_{\text{Lasso}} = \sum_{i=1}^{n}(y_i - X_i\beta)^2 + \alpha \sum_{j=1}^{p}|\beta_j|
$$

**Why no closed-form?** The absolute value $|\beta_j|$ is not differentiable at $\beta_j = 0$. We use **subdifferential calculus**:

$$
\frac{\partial |\beta_j|}{\partial \beta_j} = \begin{cases} +1 & \text{if } \beta_j > 0 \\ [-1, +1] & \text{if } \beta_j = 0 \\ -1 & \text{if } \beta_j < 0 \end{cases}
$$

**Coordinate descent solution (soft-thresholding):**

For each feature $j$, holding all other $\beta_k$ fixed:

$$
\beta_j \leftarrow \text{sign}(\tilde{\beta}_j) \cdot \max(|\tilde{\beta}_j| - \alpha, \; 0)
$$

where $\tilde{\beta}_j$ is the OLS solution for feature $j$ alone.

**Why this zeros out features:** If $|\tilde{\beta}_j| < \alpha$, then $\max(|\tilde{\beta}_j| - \alpha, 0) = 0$ → the coefficient becomes exactly zero. Features with weak predictive power get eliminated entirely.

**In our project:** Lasso sets 3 of 14 coefficients to zero — Gender, raw Temperature, and one composite feature. This tells us these features are redundant given the other 11.

**Geometric interpretation:** Lasso constrains $\beta$ within a **diamond** (L1 ball):

$$
\sum_{j=1}^{p}|\beta_j| \leq t
$$

The diamond has **corners on the coordinate axes**. The optimal point where the elliptical MSE contour first touches the diamond is likely at a corner, where one or more $\beta_j = 0$.

## D.4 ElasticNet — The Best of Both

$$
L_{\text{ElasticNet}} = \sum_{i=1}^{n}(y_i - X_i\beta)^2 + \alpha_1 \sum_{j=1}^{p}|\beta_j| + \alpha_2 \sum_{j=1}^{p}\beta_j^2
$$

**Why combine?** Lasso has a weakness: when features are highly correlated, it tends to pick one and zero out the others arbitrarily. Ridge keeps all correlated features but with reduced coefficients. ElasticNet groups correlated features — it selects groups together (Lasso part) while maintaining stability (Ridge part).

---

# Part E: Feature Selection — How We Know Which Features Matter

## E.1 Method 1: Pearson Correlation Ranking

Rank features by $|r|$ with the target:

| Rank | Feature | $|r|$ | Interpretation |
|------|---------|-------|----------------|
| 1 | Shock_Index | 0.461 | Best single predictor — captures HR+BP interaction |
| 2 | SpO2_Deficit | 0.421 | Oxygen deficit is a strong risk signal |
| 3 | Respiratory_Rate | 0.383 | Fast breathing = stress response |
| 4 | Systolic_BP | 0.352 | Low BP = poor perfusion |
| 5 | Rate_Pressure_Product | 0.298 | Cardiac workload indicator |
| 6 | Age | 0.274 | Older patients are more vulnerable |
| ... | Gender | 0.013 | Almost no correlation → Lasso eliminates it |

**Limitation:** Pearson correlation only detects **linear** relationships. A U-shaped relationship (e.g., both very high and very low temperature are dangerous) would show $r \approx 0$ even though the feature is important. This is why we also compute `Temp_Deviation = |Temp - 36.6|` which converts the U-shape into a linear relationship.

## E.2 Method 2: Lasso Automatic Selection

Lasso provides **mathematically principled** feature selection — it uses the data to decide which features to keep. This is more rigorous than manual selection because it accounts for feature interactions and redundancy.

**Why Lasso eliminated Gender ($\beta = 0$):**

Gender has almost zero correlation with Risk Score ($|r| = 0.013$). Even in the presence of other features, Gender adds no predictive information. The L1 penalty pushes its coefficient below the soft-threshold → exactly zero.

**Why Lasso kept Shock_Index despite multicollinearity with HR and SBP:**

Shock_Index ($HR/SBP$) captures the **interaction** between heart rate and blood pressure that neither captures alone. Even though it's correlated with both HR and SBP, it provides unique predictive information. Lasso recognizes this and keeps it.

## E.3 Method 3: Coefficient Magnitude (After Standardization)

After StandardScaler, coefficients are directly comparable:

| Feature | Multiple LR Coef | Meaning |
|---------|-------------------|---------|
| Respiratory_Rate | **+0.496** | Strongest positive predictor. 1σ increase → +0.496 risk |
| Rate_Pressure_Product | **+0.438** | High cardiac workload → high risk |
| Pulse_Pressure | **−0.364** | Wide pulse pressure → lower risk (healthy heart) |
| Systolic_BP | **−0.292** | Higher BP → lower risk (adequate perfusion) |
| Shock_Index | **+0.279** | Higher SI → hemodynamic instability |
| Age | **+0.224** | Older → higher risk |
| Gender | **−0.013** | Essentially zero → not important |

---

# Part F: Evaluation Metrics — What R² Really Means

## F.1 R² from a Probability Perspective

$$
R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}
$$

**Statistical interpretation:** $R^2$ is the proportion of total variance in $y$ that is "explained" by the model.

**Decomposition:**

$$
\underbrace{\sum(y_i - \bar{y})^2}_{SS_{tot}} = \underbrace{\sum(\hat{y}_i - \bar{y})^2}_{SS_{reg}} + \underbrace{\sum(y_i - \hat{y}_i)^2}_{SS_{res}}
$$

$$
\text{Total variance} = \text{Explained variance} + \text{Unexplained variance}
$$

$$
R^2 = \frac{SS_{reg}}{SS_{tot}} = \frac{\text{Explained}}{\text{Total}}
$$

**Our R² = 0.5715 means:** 57.15% of the variation in Risk Score is explained by our 14 vital sign features. The remaining 42.85% is due to factors we don't measure (medications, comorbidities, lab results, genetics, etc.).

## F.2 Why Adjusted R² Exists

R² has a mathematical flaw — it **never decreases** when you add features, even random noise features:

$$
R^2_{\text{new}} \geq R^2_{\text{old}} \quad \text{always, for any added feature}
$$

**Proof sketch:** Adding a feature gives OLS an extra dimension to minimize the loss. At worst, it sets the new coefficient to zero and achieves the same loss. In practice, it finds a slightly lower loss.

Adjusted R² corrects this:

$$
R^2_{adj} = 1 - (1 - R^2) \cdot \frac{n-1}{n-p-1}
$$

The penalty factor $\frac{n-1}{n-p-1}$ increases as $p$ (features) increases. If a new feature doesn't sufficiently improve $R^2$, the Adjusted $R^2$ will **decrease**.

**In our project:**
- Multiple LR (14 features): $R^2 = 0.5715$, $R^2_{adj} = 0.5613$ (gap = 0.010)
- Polynomial (119 features): $R^2 = 0.5731$, $R^2_{adj} = 0.4673$ (gap = 0.106!)

The huge gap for Polynomial means most of those 119 features are noise — Adjusted R² correctly identifies this.

## F.3 Confidence Interval for R²

With $n = 600$ test samples and $R^2 = 0.57$, the approximate 95% confidence interval is:

$$
R^2 \pm 1.96 \sqrt{\frac{4R^2(1-R^2)^2}{n}} \approx 0.57 \pm 0.05
$$

So our true $R^2$ likely falls in $[0.52, 0.62]$.

---

# Part G: 80 Interview Q&A

## Section 1: Probability & Statistics (Q1–Q15)

### Q1: What is the Central Limit Theorem, and why does it matter for our project?

The CLT states that the sampling distribution of the mean of any independent random variable approaches a Normal distribution as the sample size increases, regardless of the original distribution. In our project, this matters because: (1) It justifies using the Normal distribution assumption for our vital signs. (2) It ensures our OLS estimates converge to the true coefficients as we collect more data. (3) It validates the use of MSE as a loss function (since MSE is optimal under normality).

### Q2: What is the difference between a population parameter and a sample statistic?

A population parameter (e.g., $\mu$, $\sigma$) describes the entire population and is fixed but unknown. A sample statistic (e.g., $\bar{x}$, $s$) is computed from data and is an estimate of the parameter. With our 3,000 patients, $\bar{HR} = 75.2$ is a sample statistic estimating the true population mean heart rate $\mu_{HR}$.

### Q3: Why do we divide by $n-1$ when computing sample variance?

Bessel's correction. The sample mean $\bar{x}$ is computed from the same data, consuming one degree of freedom. Without the correction, we systematically underestimate variance. The proof uses the identity $\sum(x_i - \bar{x})^2 = \sum(x_i - \mu)^2 - n(\bar{x} - \mu)^2$, which shows the sample version is always smaller than the population version.

### Q4: What does it mean when two features are "multicollinear"?

Multicollinearity means two or more features are highly linearly correlated. In our project, Systolic_BP and MAP have $r > 0.9$ because MAP is computed from SBP. This causes the matrix $X^TX$ to be nearly singular, making OLS coefficients unstable — small data changes cause large coefficient swings. Ridge regression fixes this by adding $\alpha I$.

### Q5: How do you test if a coefficient is statistically significant?

Using a t-test. For coefficient $\beta_j$, compute $t = \frac{\hat{\beta}_j}{SE(\hat{\beta}_j)}$ where $SE = \sigma\sqrt{[(X^TX)^{-1}]_{jj}}$. Under the null hypothesis $H_0: \beta_j = 0$, this follows a t-distribution with $n - p - 1$ degrees of freedom. If $|t| > t_{critical}$ (or p-value < 0.05), we reject $H_0$ and conclude the feature is statistically significant.

### Q6: What is a p-value in the context of regression?

The p-value for coefficient $\beta_j$ is the probability of observing a coefficient as extreme as $\hat{\beta}_j$ if the true coefficient were zero. A p-value of 0.03 means there's a 3% chance of seeing this result by random chance. p-value < 0.05 is conventionally considered "statistically significant."

### Q7: What is heteroscedasticity and how do you detect it?

Heteroscedasticity means the variance of residuals is not constant — it changes with the predicted value. We detect it using the Residuals vs. Predicted plot (Chart 10). If the scatter forms a funnel shape (wider spread on one side), heteroscedasticity is present. Our plot shows approximately uniform spread, confirming homoscedasticity.

### Q8: What are degrees of freedom in regression?

Total degrees of freedom = $n - 1$ (the -1 accounts for estimating the mean). Regression uses $p$ degrees of freedom (one per coefficient). Residual degrees of freedom = $n - p - 1$. With 600 test samples and 14 features: residual df = 600 - 14 - 1 = 585.

### Q9: What is the F-test in regression?

The F-test evaluates whether the model as a whole is statistically significant. $F = \frac{SS_{reg}/p}{SS_{res}/(n-p-1)} = \frac{\text{Explained variance per feature}}{\text{Unexplained variance per residual df}}$. A large F-statistic (and small p-value) means the model explains significantly more variance than a no-feature model.

### Q10: Explain Type I and Type II errors in the context of patient risk.

Type I error (false positive): The model flags a patient as high-risk when they are actually stable. Cost: unnecessary nurse attention, alert fatigue. Type II error (false negative): The model says "low risk" but the patient is actually deteriorating. Cost: potentially fatal delayed intervention. In healthcare, Type II is far more dangerous, which is why we may want to set a lower threshold for risk alerts.

### Q11: What is the Law of Large Numbers, and how does it apply?

The LLN states that as sample size increases, the sample mean converges to the population mean. With 3,000 patients, our sample statistics (means, variances, correlations) are reliable estimates. If we only had 30 patients, our model would be unreliable due to high sampling variability.

### Q12: What is a confidence interval for a regression coefficient?

A 95% CI for $\beta_j$ is $\hat{\beta}_j \pm t_{0.025, n-p-1} \cdot SE(\hat{\beta}_j)$. If the CI includes zero, the coefficient is not statistically significant at the 5% level. If the CI is entirely positive or entirely negative, the direction of the effect is reliable.

### Q13: What does it mean that residuals should be normally distributed?

If residuals are normal, then: (1) OLS is the maximum likelihood estimator. (2) t-tests and F-tests for coefficients are exact (not approximate). (3) Prediction intervals are accurate. We check this with residual histograms (Chart 5) — they should look bell-shaped and centered at zero.

### Q14: What is the difference between correlation and regression?

Correlation measures the strength and direction of a linear association (symmetric: $r_{XY} = r_{YX}$). Regression estimates the specific mathematical function mapping X to Y (asymmetric: regressing Y on X gives different results than X on Y). Correlation is descriptive; regression is predictive.

### Q15: What is the standard error of the regression (SER)?

$SER = \sqrt{\frac{SS_{res}}{n - p - 1}} = \sqrt{\frac{\sum(y_i - \hat{y}_i)^2}{n - p - 1}}$. It estimates the standard deviation of the error term $\varepsilon$. In our project, SER ≈ 0.86, meaning predictions typically deviate from truth by about 0.86 risk score points.

---

## Section 2: Linear Regression Theory (Q16–Q30)

### Q16: Why is it called "Ordinary" Least Squares?

"Ordinary" distinguishes it from Generalized Least Squares (GLS) and Weighted Least Squares (WLS). OLS assumes equal weight for all observations and constant error variance. GLS allows different variances per observation.

### Q17: Can you derive the slope of Simple LR from scratch?

Yes. Minimize $L = \sum(y_i - \beta_0 - \beta_1 x_i)^2$. Take $\frac{\partial L}{\partial \beta_1} = -2\sum x_i(y_i - \beta_0 - \beta_1 x_i) = 0$. Substituting $\beta_0 = \bar{y} - \beta_1\bar{x}$ and solving gives $\beta_1 = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$.

### Q18: What happens if $X^TX$ is singular (not invertible)?

If features are perfectly collinear (e.g., $x_3 = 2x_1 + x_2$), $X^TX$ has zero determinant and cannot be inverted. OLS has infinitely many solutions. Ridge fixes this because $(X^TX + \alpha I)$ is always invertible for $\alpha > 0$.

### Q19: What is the geometric interpretation of least squares?

The predicted values $\hat{y} = X\beta$ lie in the column space of $X$. OLS finds the point in this subspace closest to $y$ — this is the **orthogonal projection** of $y$ onto the column space. The residuals $y - \hat{y}$ are perpendicular to the column space.

### Q20: Why does Polynomial Regression barely improve over Multiple LR in our project?

$R^2$ increased only from 0.5715 to 0.5731 (+0.0016). This means the vital signs → risk relationship is approximately linear. The squared terms ($HR^2$, $SBP^2$) and interaction terms ($HR \times SBP$) add negligible predictive power. Adjusted $R^2$ actually dropped from 0.5613 to 0.4673 — confirming the 105 extra features are mostly noise.

### Q21: What is the condition number, and why does it matter?

The condition number of $X^TX$ measures how sensitive the solution is to small perturbations. $\kappa = \frac{\lambda_{max}}{\lambda_{min}}$ where $\lambda$ are eigenvalues. High condition number ($>30$) indicates multicollinearity. Ridge reduces the condition number by increasing all eigenvalues by $\alpha$.

### Q22: Explain the bias-variance tradeoff using our 6 models.

Simple LR: high bias (too simple), low variance → underfits. Multiple LR: moderate bias, moderate variance → good balance. Polynomial: low bias, high variance → overfits (Adj R² drops). Ridge: slightly higher bias than MLR, lower variance → slightly better generalization. Lasso: moderate bias (eliminates features), lower variance → parsimonious. ElasticNet: balanced between Lasso and Ridge.

### Q23: What assumptions does Linear Regression make that might be violated in healthcare?

(1) Linearity — vital signs may have threshold effects (HR=100 is fine, HR=140 is emergency). (2) Independence — repeated measurements on the same patient are correlated. (3) Normality — risk scores may be right-skewed (most patients are low-risk). (4) Homoscedasticity — model errors might be larger for high-risk patients (harder to predict).

### Q24: What is the hat matrix, and what does it tell us?

$H = X(X^TX)^{-1}X^T$. The predicted values are $\hat{y} = Hy$. Diagonal elements $h_{ii}$ measure each observation's leverage — how much influence point $i$ has on its own prediction. High-leverage points (elderly patients with extreme vitals) can disproportionately affect the model.

### Q25: What is Cook's distance?

Cook's distance measures how much all predicted values change when observation $i$ is removed. $D_i = \frac{(\hat{y} - \hat{y}_{(i)})^T(\hat{y} - \hat{y}_{(i)})}{p \cdot MSE}$. Points with $D_i > 1$ are highly influential. This helps identify patients whose unusual vital signs are "pulling" the regression line.

### Q26: How does Ridge choose which features to shrink most?

Ridge shrinks features proportional to their eigenvalue contribution. Features aligned with small eigenvalues of $X^TX$ (high multicollinearity directions) get shrunk the most. Features aligned with large eigenvalues (independent directions with high variance) get shrunk the least.

### Q27: Can Lasso select more features than samples ($p > n$)?

No. Lasso selects at most $n$ features when $p > n$. This is a limitation. ElasticNet overcomes this — the L2 component allows grouping of correlated features even when $p > n$.

### Q28: What is the LARS algorithm for Lasso?

Least Angle Regression (LARS) is an efficient algorithm that computes the entire Lasso solution path (all values of $\alpha$) in one pass. It starts with all coefficients at zero and increases them one at a time, always in the direction most correlated with the current residual.

### Q29: How do you choose the best $\alpha$ for Ridge/Lasso?

Using cross-validation. Try many $\alpha$ values (e.g., $10^{-4}$ to $10^{4}$), compute 5-fold CV R² for each, and pick the $\alpha$ with the highest CV score. Scikit-learn's `RidgeCV` and `LassoCV` do this automatically.

### Q30: What is the difference between L1 and L2 norms geometrically?

L2 norm ($\|\beta\|_2 = \sqrt{\sum\beta_j^2}$) defines a sphere — smooth, no corners. L1 norm ($\|\beta\|_1 = \sum|\beta_j|$) defines a diamond — corners on coordinate axes. The MSE contour (an ellipse) first touches the diamond at a corner (sparse solution) but touches the sphere at a smooth point (dense solution).

---

## Section 3: Loss Functions & Optimization (Q31–Q45)

### Q31: Prove that MSE is equivalent to MLE under Gaussian errors.

Given $y_i = X_i\beta + \varepsilon_i$ where $\varepsilon_i \sim N(0, \sigma^2)$, the likelihood is $L = \prod \frac{1}{\sigma\sqrt{2\pi}}\exp(-\frac{(y_i-X_i\beta)^2}{2\sigma^2})$. Log-likelihood: $\ell = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum(y_i-X_i\beta)^2$. Maximizing $\ell$ w.r.t. $\beta$ is equivalent to minimizing $\sum(y_i-X_i\beta)^2$ since the first term doesn't depend on $\beta$. This is exactly $n \times MSE$.

### Q32: When would you use MAE instead of MSE?

When outliers are present and you don't want them to dominate the model. MAE treats an error of 10 as 10× worse than an error of 1 (linear). MSE treats it as 100× worse (quadratic). In healthcare with occasional extreme values (coding errors, equipment malfunctions), MAE is more robust.

### Q33: What is the Huber loss and when would you use it?

$$
L_\delta(e) = \begin{cases} \frac{1}{2}e^2 & \text{if } |e| \leq \delta \\ \delta|e| - \frac{1}{2}\delta^2 & \text{if } |e| > \delta \end{cases}
$$

Huber loss behaves like MSE for small errors and MAE for large errors. Use it when you want the statistical efficiency of MSE but robustness of MAE. The parameter $\delta$ controls the transition point.

### Q34: Why is MAPE problematic in our project?

MAPE = $\frac{1}{n}\sum\frac{|y_i - \hat{y}_i|}{|y_i|}$. When $y_i$ is near zero (low-risk patients with Risk Score ≈ 0.1), even a small absolute error (0.5) produces a percentage error of 500%. This makes MAPE astronomically large and meaningless for our data.

### Q35: What is gradient descent and why don't we need it for OLS?

Gradient descent iteratively updates $\beta \leftarrow \beta - \eta \nabla L$, taking steps in the direction that reduces loss. OLS doesn't need it because we have a **closed-form solution** (Normal Equation). However, Lasso and ElasticNet use coordinate descent because the L1 penalty makes a closed-form solution impossible.

### Q36: What is the difference between batch and stochastic gradient descent?

Batch GD computes the gradient using all $n$ samples — exact but slow for large $n$. Stochastic GD uses one random sample — noisy but fast. Mini-batch GD (most common) uses a random subset. For Linear Regression with the Normal Equation, none of these are needed.

### Q37: What happens to MSE as model complexity increases?

Training MSE always decreases (or stays the same) as you add features. Test MSE initially decreases (model improves) then increases (overfitting). The optimal complexity is where test MSE is minimized — this is the bias-variance tradeoff sweet spot.

### Q38: How do cross-validation and test error relate?

Cross-validation estimates the expected test error by averaging over K held-out folds. It's more reliable than a single train/test split because it uses all data for both training and validation. Our 5-fold CV R² ≈ 0.57 closely matches the test R² = 0.5715, confirming stable performance.

### Q39: What is the difference between training loss and validation loss?

Training loss measures how well the model fits the data it was trained on. Validation loss measures how well it generalizes to unseen data. A large gap (training loss << validation loss) indicates overfitting. In our learning curve (Chart 11), both converge → no overfitting.

### Q40: Why is R² not the only metric we should report?

R² doesn't tell you the magnitude of errors (a model with R²=0.9 could still have large absolute errors). It doesn't distinguish between different error patterns (systematic over-prediction vs. random errors). We also report MAE (average error magnitude), RMSE (error in target units), and Adjusted R² (penalized for complexity).

---

## Section 4: Feature Engineering & Selection (Q41–Q55)

### Q41: Why is Shock Index a better predictor than Heart Rate alone?

Heart Rate alone is ambiguous: HR=95 could be a fit young person after walking (normal) or an elderly patient with internal bleeding (dangerous). Shock Index = HR/SBP disambiguates: HR=95, SBP=120 → SI=0.79 (normal) vs. HR=95, SBP=75 → SI=1.27 (shock). By dividing by SBP, we contextualize the heart rate.

### Q42: Why use $|Temp - 36.6|$ instead of raw Temperature?

Raw temperature has a U-shaped relationship with risk: both fever (38.5°C) and hypothermia (35.0°C) are dangerous, but they are on opposite sides of normal. Pearson correlation with a U-shape is near zero. The absolute deviation transforms this into a monotonically increasing relationship: $|38.5 - 36.6| = 1.9$ and $|35.0 - 36.6| = 1.6$ — both positive, both indicating abnormality.

### Q43: What is the curse of dimensionality?

As the number of features increases, the volume of the feature space grows exponentially. Data becomes sparse — each data point is "far" from every other point. With 119 polynomial features and only 2,400 training samples, we have ~20 samples per feature — borderline for reliable regression. This is why Polynomial Regression barely improves: there isn't enough data to reliably estimate 119 coefficients.

### Q44: What is feature interaction, and why is $HR \times SBP$ useful?

An interaction means the effect of one feature depends on the value of another. $HR \times SBP$ captures a specific clinical scenario: the Rate-Pressure Product (cardiac workload). A patient with both high HR AND high SBP is under much more cardiac stress than either alone would suggest. The interaction term captures this synergy that individual features miss.

### Q45: How does StandardScaler affect feature importance interpretation?

Before scaling, coefficient magnitudes depend on feature units — a coefficient of 0.5 for SBP (range 60–200) is not comparable to 0.5 for Temperature (range 34–41). After scaling (z-score), both features have σ=1, so a coefficient of 0.5 means "a 1-standard-deviation change in this feature changes the risk by 0.5." This makes coefficients directly comparable.

### Q46: What is VIF and how does it detect multicollinearity?

Variance Inflation Factor: $VIF_j = \frac{1}{1 - R^2_j}$ where $R^2_j$ is the R² from regressing feature $j$ on all other features. VIF > 5 suggests moderate multicollinearity; VIF > 10 is severe. MAP would have high VIF because it's computed from SBP and DBP.

### Q47: Why not just remove all correlated features manually?

Because: (1) You might remove the wrong one — the feature you keep might be less predictive than the one you remove. (2) You lose information — even correlated features carry slightly different signals. (3) Lasso does this automatically and optimally. Manual removal requires domain expertise and is subjective.

### Q48: How would you add temporal features if you had time-series data?

Compute rolling statistics: $\text{HR\_mean\_12h} = \frac{1}{k}\sum_{t-k}^{t} HR_t$, $\text{HR\_slope} = \frac{Cov(time, HR)}{Var(time)}$, $\text{HR\_std\_12h}$, $\text{HR\_delta} = HR_t - HR_{t-1}$. These capture trends that single-point measurements miss. A rising heart rate (positive slope) is more concerning than a stable one.

### Q49: What is one-hot encoding and when would we need it?

One-hot encoding converts categorical variables into binary columns: Gender="Male" → [1,0], Gender="Female" → [0,1]. In our data, Gender is already binary (0/1), so no encoding is needed. If we had a "Department" feature with 5 categories, we'd create 4 binary columns (one is dropped to avoid the "dummy variable trap").

### Q50: What is the dummy variable trap?

If a categorical variable has $k$ categories and you create $k$ binary columns, they sum to 1 for every row — creating perfect multicollinearity. The solution: drop one category (the "reference") and use $k-1$ columns. The dropped category's effect is absorbed into the intercept.

---

## Section 5: Model Evaluation & Diagnostics (Q51–Q65)

### Q51: How do you interpret the residual plot in Chart 10?

Random scatter around zero → assumptions met. Funnel shape → heteroscedasticity. Curved pattern → non-linearity (need polynomial or interaction terms). Our plot shows random scatter, confirming the linear assumption is reasonable.

### Q52: What does the learning curve (Chart 11) tell us about bias vs. variance?

When both training and CV curves are low → high bias (underfitting, model too simple). When training curve is high but CV curve is low → high variance (overfitting, model too complex). When both converge at a moderate level → good balance. Our curves converge at R²≈0.57 → the model has reached its capacity with linear features.

### Q53: How do you choose between R², MAE, and RMSE for reporting?

Report all three. R² communicates "proportion explained" (for statisticians). MAE communicates "average error magnitude" (for clinicians: "predictions are off by ~0.68 points"). RMSE communicates "typical error" but penalizes large errors more (for hospital administrators concerned about worst-case scenarios).

### Q54: What is a QQ-plot and how would it help assess normality of residuals?

A QQ-plot plots residual quantiles against theoretical Normal quantiles. If residuals are truly normal, points fall on a straight line. Deviations indicate: S-shape → heavy tails; banana → skewness. We use residual histograms (Chart 5) as a simpler visual check.

### Q55: If R² = 0.57, does that mean the model is "bad"?

No. R² must be interpreted in context. In physics (controlled experiments), R² < 0.9 might be bad. In healthcare (noisy biological data), R² = 0.57 with only vital signs (no labs, no history) is meaningful. Published vital-signs-only models achieve R² = 0.3–0.6. The important question is: "Is this useful for clinical decision-making?" — and a model that identifies the top 20% highest-risk patients is clinically valuable even at R² = 0.57.

### Q56: What is overfitting, and how do we detect it in our results?

Overfitting = model learns noise in training data, fails on new data. Detection: large gap between training and test performance. In our results, Polynomial has training R²≈0.58 but Adj R² = 0.47 (large gap from R² = 0.57) → mild overfitting from 119 features. Multiple LR shows R² = 0.5715 and Adj R² = 0.5613 → small gap → no overfitting.

### Q57: What is cross-validation, and why is 5-fold standard?

K-fold CV splits data into K equal parts. Train on K-1 parts, evaluate on the held-out part. Repeat K times. Average the K scores. 5-fold is standard because: (1) Each test fold has 20% of data — large enough for stable metrics. (2) Training uses 80% — close to the full dataset. (3) 5 iterations are computationally manageable. (4) Empirically, 5-fold gives lower variance than 2-fold and similar variance to 10-fold.

### Q58: What is the difference between validation set and test set?

Validation set is used during model development to tune hyperparameters (e.g., choosing $\alpha$ for Ridge). Test set is used ONLY at the very end for final evaluation — never during training or tuning. Using the test set for decisions is "data leakage" and leads to overoptimistic results.

### Q59: How would you perform a statistical test to compare two models?

Use the paired t-test on cross-validation scores. For each fold $k$, compute $d_k = R^2_{model_A,k} - R^2_{model_B,k}$. Test $H_0: \mu_d = 0$ using $t = \frac{\bar{d}}{SE(\bar{d})}$. If p-value < 0.05, the difference is statistically significant. In our case, Multiple LR vs. Ridge would likely show no significant difference ($R^2$ differs by only 0.0001).

### Q60: What is the prediction interval vs. confidence interval for a new patient?

Confidence interval for $E[\hat{y}|x]$: estimates uncertainty in the **mean** prediction at $x$. Prediction interval for an individual $y_i$: estimates where a **specific new patient's** risk score will fall. Prediction intervals are always wider because they include both estimation uncertainty and individual variability ($\sigma^2$).

---

## Section 6: Clinical Application & Deployment (Q61–Q70)

### Q61: A doctor asks: "Why should I trust your equation?" What do you say?

"The equation is derived from 3,000 patient records using a mathematically proven method (OLS) that has been the standard in statistics for 200+ years. Each coefficient has a clear clinical interpretation — for example, a 1-standard-deviation increase in Respiratory Rate increases the risk score by 0.496. The model explains 57% of risk variation using only routine vital signs. It's not a black box — you can see exactly how each vital sign contributes."

### Q62: A nurse asks: "What Risk Score should trigger an alert?" What do you recommend?

Use the model's prediction distribution to set clinically meaningful thresholds. From our data, the 75th percentile of Risk Score ≈ 4.5 and 90th percentile ≈ 5.8. I'd recommend: Green (0–3, stable), Yellow (3–5, monitor), Orange (5–7, assess soon), Red (7+, immediate assessment). These thresholds should be validated with clinical staff and adjusted based on false alarm tolerance.

### Q63: What if the hospital's data distribution differs from our training data?

This is called "dataset shift" or "domain shift." The model should be retrained on local data. Specifically: collect 500+ patients from the target hospital, retrain the same pipeline, and compare performance. If the local R² drops significantly, it means the hospital's patient population has different vital sign patterns.

### Q64: How do you explain R² = 0.57 to a hospital administrator who expected 95%?

"R² = 0.57 means vital signs explain 57% of risk — the remaining 43% comes from factors we don't measure: medication effects, lab results, patient history, and biological randomness. A weather forecasting model that explains 57% of tomorrow's temperature using only today's cloud cover would be considered useful. Adding lab values (hemoglobin, lactate, creatinine) would likely push R² above 0.75, which is a clear next step."

### Q65: What is the minimum dataset size needed for reliable Linear Regression?

Rule of thumb: at least 10–20 observations per feature. With 14 features, we need 140–280 minimum. We have 2,400 training samples (171 per feature) — well above threshold. For Polynomial (119 features), we'd need 1,190–2,380 — our 2,400 is borderline, which explains why Polynomial barely improves.

---

## Section 7: Advanced & Tricky Questions (Q66–Q80)

### Q66: Can R² be negative?

Yes. If the model is worse than simply predicting the mean for every patient, $SS_{res} > SS_{tot}$, and $R^2 < 0$. This can happen with heavily regularized models or when applying a model trained on one population to a completely different population.

### Q67: Is OLS a special case of Maximum Likelihood Estimation?

Yes — OLS equals MLE when errors are normally distributed with constant variance. This is the Gauss-Markov connection. If errors are not normal (e.g., heavy-tailed), MLE would give different estimates than OLS.

### Q68: What is regularization path, and how do you interpret it?

The regularization path plots coefficient values as $\alpha$ varies from 0 to ∞. At $\alpha = 0$: OLS coefficients. As $\alpha$ increases: Ridge shrinks all toward zero; Lasso eliminates features one by one. The path shows which features are "strongest" (last to be eliminated) — in our case, Respiratory Rate and Shock Index survive the longest.

### Q69: Can you use Linear Regression for classification (e.g., deterioration yes/no)?

Technically yes, but it's suboptimal. Linear Regression predicts continuous values (possibly outside [0,1]), while classification needs probabilities. Logistic Regression is the correct analog — it applies the sigmoid function to the linear combination: $P(y=1) = \frac{1}{1+e^{-X\beta}}$.

### Q70: What is the connection between Ridge and Bayesian regression?

Ridge Regression is equivalent to Bayesian Linear Regression with a Gaussian prior on the coefficients: $\beta_j \sim N(0, \frac{\sigma^2}{\alpha})$. The Ridge penalty $\alpha\|\beta\|^2$ corresponds to the log of this prior. Lasso corresponds to a Laplace (double-exponential) prior. This Bayesian interpretation provides a principled way to choose $\alpha$.

### Q71: What happens if you forget to standardize features before Ridge/Lasso?

The regularization penalty $\alpha\sum\beta_j^2$ penalizes large coefficients. Without standardization, features with large scales (SBP: 60–200) have small coefficients and features with small scales (Temperature: 34–41) have large coefficients. Lasso would unfairly eliminate the large-scale features, even if they're important.

### Q72: How would you handle a categorical variable with 50 categories?

One-hot encoding creates 49 columns — this is manageable. But with 500+ categories, use target encoding (replace each category with the mean target value for that category) or embedding (learned representation, common in deep learning). For our project with binary Gender, this isn't an issue.

### Q73: What is the AIC/BIC criterion, and how would you use it for model selection?

AIC = $n\log(MSE) + 2p$. BIC = $n\log(MSE) + p\log(n)$. Both balance goodness-of-fit (MSE) against complexity ($p$). BIC penalizes complexity more heavily than AIC. Lower is better. You'd compute AIC/BIC for each model and select the one with the lowest value — this is an alternative to using Adjusted R².

### Q74: What is the difference between parametric and non-parametric models?

Parametric models (Linear Regression) assume a fixed functional form ($y = X\beta + \varepsilon$) with a fixed number of parameters. Non-parametric models (k-NN, kernel regression) don't assume a specific form — they let the data speak. Linear Regression is parametric: once we learn 14 coefficients + 1 intercept, the model is fully specified.

### Q75: If two models have the same R², which one should you prefer?

The simpler one (Occam's Razor). In our case, Multiple LR ($R^2 = 0.5715$, 14 features) is preferred over Polynomial ($R^2 = 0.5731$, 119 features). The 0.0016 improvement doesn't justify 8.5× more parameters.

### Q76: What is the expected value of the OLS estimator $\hat{\beta}$?

$E[\hat{\beta}] = E[(X^TX)^{-1}X^Ty] = (X^TX)^{-1}X^T E[y] = (X^TX)^{-1}X^T X\beta = \beta$. OLS is **unbiased** — on average, it recovers the true coefficients. Ridge is biased: $E[\hat{\beta}_{Ridge}] = (X^TX + \alpha I)^{-1}X^TX\beta \neq \beta$.

### Q77: What is the variance of the OLS estimator?

$\text{Var}(\hat{\beta}) = \sigma^2(X^TX)^{-1}$. If $X^TX$ has small eigenvalues (multicollinearity), the inverse has large eigenvalues, and coefficient variances are large. Ridge adds $\alpha I$, shrinking the inverse, reducing variance.

### Q78: How do you know when your model needs more data vs. more features?

Learning curve diagnosis: If training and CV curves have converged (as in our project) → more data won't help. You need better features or a more complex model. If training and CV curves are still diverging → more data will help close the gap.

### Q79: Can you explain the entire pipeline in one paragraph?

We load 3,000 patient records with 8 vital sign features from Kaggle, engineer 6 clinical composite features (Shock Index, MAP, etc.) expanding to 14 total, standardize all features using z-score normalization, split 80/20 into train/test sets, train 6 Linear Regression variants (Simple, Multiple, Polynomial, Ridge, Lasso, ElasticNet) where the Normal Equation $\beta = (X^TX)^{-1}X^Ty$ gives the closed-form optimal coefficients for most models, evaluate each using R², MAE, RMSE, and Adjusted R², visualize results with 12 charts including actual-vs-predicted, residual distributions, coefficient comparisons, and learning curves, and conclude that Multiple Linear Regression ($R^2 = 0.5715$) provides the best balance of accuracy and simplicity for clinical deployment.

### Q80: If you could only tell a reviewer ONE thing about your results, what would it be?

"Standard vital signs alone, combined through clinically motivated feature engineering and Linear Regression, can explain 57% of patient health risk variation — providing a transparent, interpretable, and immediately deployable early warning tool that requires no specialized hardware, no lab results, and no clinical expertise beyond standard vital sign measurement."

---

*Prepared for VitalSignsAI V2 — UMC HCMC Graduate Thesis, March 2026.*
*For a master's student in Probability & Statistics who wants to understand every formula from first principles.*
