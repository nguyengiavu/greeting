# VitalSignsAI — Complete Learning Glossary

## A Student's Guide to Every Term, Algorithm, Formula & Concept

> This document explains **every technical term, mathematical formula, algorithm,
> and clinical concept** used in the VitalSignsAI project and presentation slides.
> Written for new students with no prior ML or clinical informatics background.

---

## Table of Contents

1. [Clinical & Medical Terms](#1-clinical--medical-terms)
2. [Vital Signs — What They Are & Why They Matter](#2-vital-signs--what-they-are--why-they-matter)
3. [Clinical Scoring Systems](#3-clinical-scoring-systems)
4. [Clinical Composite Features & Formulas](#4-clinical-composite-features--formulas)
5. [Data Science & Statistics Fundamentals](#5-data-science--statistics-fundamentals)
6. [Feature Engineering Techniques](#6-feature-engineering-techniques)
7. [Machine Learning — Core Concepts](#7-machine-learning--core-concepts)
8. [The 5 Algorithms (In Depth)](#8-the-5-algorithms-in-depth)
9. [Evaluation Metrics & Formulas](#9-evaluation-metrics--formulas)
10. [Visualization & Chart Types](#10-visualization--chart-types)
11. [Software & Tools](#11-software--tools)
12. [Mathematical Notation Reference](#12-mathematical-notation-reference)
13. [Acronyms Quick Reference](#13-acronyms-quick-reference)

---

## 1. Clinical & Medical Terms

### Patient Deterioration
A worsening of a patient's clinical condition that, if not recognized and treated, leads to critical events such as cardiac arrest, respiratory failure, or death. Deterioration often follows a predictable pattern — subtle vital sign changes occur 6–24 hours before the critical event.

### Escalation
The process of increasing the level of clinical care for a patient. Examples: calling a Rapid Response Team (RRT), transferring a patient to the ICU, starting emergency medications. Our AI system aims to trigger escalation earlier.

### Rapid Response Team (RRT)
A team of critical care specialists (typically an ICU doctor, nurse, and respiratory therapist) who respond to bedside emergencies on general hospital wards. When a nurse is concerned about a patient, they "call an RRT."

### ICU (Intensive Care Unit)
The hospital ward with the highest level of monitoring and life support. Patients in ICU have continuous vital sign monitoring, 1:1 or 1:2 nurse ratios, and access to ventilators and vasopressors.

### Code Blue
A hospital emergency code meaning a patient has had a cardiac arrest (heart stopped) or respiratory arrest (stopped breathing). Code Blue is the worst outcome our system tries to prevent by detecting problems earlier.

### Sepsis
A life-threatening condition where the body's response to infection damages its own organs. Vital sign pattern: rising heart rate, falling blood pressure, rising temperature, rising respiratory rate, falling SpO2. Sepsis is the #1 cause of preventable hospital death worldwide.

### Hemorrhagic Shock
Dangerously low blood pressure caused by severe blood loss (internal or external bleeding). Vital sign pattern: rapidly rising heart rate (the heart compensates by beating faster), falling blood pressure, falling temperature, rising respiratory rate.

### Cardiac Decompensation
Heart failure worsening to the point where the heart cannot pump enough blood. Vital sign pattern: very fast or very slow heart rate, severely low blood pressure, falling SpO2 (fluid backs up into lungs).

### Respiratory Failure
The lungs cannot provide enough oxygen or remove enough carbon dioxide. Vital sign pattern: falling SpO2 (the hallmark sign), rising respiratory rate (the body tries to compensate by breathing faster), rising heart rate.

### Comorbidity
Other diseases a patient already has. Example: a 75-year-old patient with diabetes and heart disease has two comorbidities. Comorbidities make deterioration harder to predict because baseline vital signs may already be abnormal.

### ADT (Admission-Discharge-Transfer)
The hospital record system that tracks when patients are admitted, discharged, or transferred between departments. ADT data is the backbone of hospital operational analytics.

### HIS (Hospital Information System)
The main software system hospitals use to manage patient records, orders, lab results, and billing. At UMC HCMC, the HIS stores vital signs that our system would read from.

### BHXH (Bảo hiểm xã hội)
Vietnam's social health insurance system. Most Vietnamese patients use BHXH coverage. Insurance type can affect length of stay and treatment patterns, which is why we include it as a feature.

### ICD-10
International Classification of Diseases, 10th Revision. A standardized coding system for diagnoses. Example: "J18.9" = Pneumonia, unspecified. Hospitals use ICD-10 codes for billing and research.

### ASA Score
American Society of Anesthesiologists physical status classification. A 1–6 scale rating a patient's overall health before surgery. ASA 1 = healthy; ASA 5 = not expected to survive without surgery.

---

## 2. Vital Signs — What They Are & Why They Matter

### Heart Rate (HR)
**What**: Number of heartbeats per minute (bpm).
**Normal range**: 60–100 bpm.
**Why it matters**: The heart speeds up to compensate for problems — low blood pressure, fever, pain, bleeding, or infection. A rising heart rate is often the FIRST sign of deterioration.
**Critical values**: <40 bpm (severe bradycardia — heart too slow) or >130 bpm (severe tachycardia — heart too fast).

### Systolic Blood Pressure (SBP)
**What**: The pressure in arteries when the heart beats (the "top number" in a blood pressure reading like 120/80).
**Normal range**: 90–140 mmHg.
**Why it matters**: Falling SBP means the heart is not pumping effectively or blood volume is low (bleeding, dehydration). Very low SBP (<70 mmHg) means organs are not receiving enough blood.
**Unit**: mmHg (millimeters of mercury — a historical unit from mercury-column pressure gauges).

### Diastolic Blood Pressure (DBP)
**What**: The pressure in arteries when the heart relaxes between beats (the "bottom number" in 120/80).
**Normal range**: 60–90 mmHg.
**Why it matters**: High DBP indicates chronic vascular stress. Very low DBP means poor perfusion.

### Respiratory Rate (RR)
**What**: Number of breaths per minute.
**Normal range**: 12–20 breaths/min.
**Why it matters**: The body breathes faster to get more oxygen or remove more carbon dioxide. Rising RR is one of the most sensitive early warning signs. A RR >25 is concerning; >30 is critical.

### SpO2 (Peripheral Oxygen Saturation)
**What**: Percentage of hemoglobin in blood that is carrying oxygen, measured by a pulse oximeter (clip on finger).
**Normal range**: 95–100%.
**Why it matters**: SpO2 <92% means the patient is hypoxemic (not enough oxygen). SpO2 <88% is a medical emergency. Even small drops (97% → 93%) can be significant.
**How it's measured**: Pulse oximeter shines red and infrared light through the finger. Oxygenated hemoglobin absorbs different wavelengths than deoxygenated hemoglobin.

### Temperature
**What**: Body core temperature.
**Normal range**: 36.1–37.2°C.
**Why it matters**: Fever (>38°C) suggests infection. Hypothermia (<35°C) can indicate sepsis, hemorrhagic shock, or environmental exposure. Both extremes are dangerous.

---

## 3. Clinical Scoring Systems

### MEWS (Modified Early Warning Score)
**What**: A simple rule-based scoring system that assigns 0–3 points for each vital sign based on how far it deviates from normal. Total range: 0–15.

**How it works**:
| Score | HR (bpm) | SBP (mmHg) | RR (/min) | SpO2 (%) | Temp (°C) |
|-------|----------|------------|-----------|----------|-----------|
| 0 | 60–100 | 90–140 | 12–20 | ≥95 | 36.1–37.2 |
| 1 | 50–60 or 100–110 | 80–90 or 140–160 | 10–12 or 20–25 | 92–95 | 35.5–36.1 or 37.2–38.0 |
| 2 | 40–50 or 110–130 | 70–80 or 160–180 | 8–10 or 25–30 | 88–92 | 35.0–35.5 or 38.0–39.0 |
| 3 | <40 or >130 | <70 or >180 | <8 or >30 | <88 | <35.0 or >39.0 |

**Alert levels used in our system**:
- MEWS 0–1: Normal
- MEWS 2–3: Low concern
- MEWS 4–5: Medium — nurse should assess
- MEWS 6–7: High — call senior doctor
- MEWS ≥8: Critical — call Rapid Response Team

**Limitation**: MEWS looks at one moment in time. A patient with HR=95 (score 0) might be fine, OR might have been at HR=65 two hours ago and is rapidly rising — MEWS cannot tell the difference.

### NEWS (National Early Warning Score)
A similar system used in the UK NHS. Slightly different thresholds and includes supplemental oxygen as a 7th parameter. Published AUC-ROC ~0.79–0.82.

---

## 4. Clinical Composite Features & Formulas

These are calculated features that combine multiple vital signs into a single number with clinical meaning.

### Shock Index (SI)

```
Shock Index = Heart Rate / Systolic Blood Pressure
```

**Example**: HR=95, SBP=90 → SI = 95/90 = 1.06

**Interpretation**:
- SI 0.5–0.7: Normal
- SI 0.7–0.9: Borderline
- SI 0.9–1.0: Compensated shock (body is struggling but managing)
- SI >1.0: Decompensated shock (emergency)

**Why it's powerful**: HR=95 alone looks normal. SBP=90 alone looks borderline. But SI=1.06 reveals serious hemodynamic instability that neither vital sign shows individually.

### Mean Arterial Pressure (MAP)

```
MAP = DBP + (SBP - DBP) / 3
```

This is NOT a simple average. It weights diastolic more because the heart spends about 2/3 of each cycle in diastole (relaxation).

**Example**: BP = 120/80 → MAP = 80 + (120-80)/3 = 93.3 mmHg

**Interpretation**:
- MAP >65 mmHg: Adequate organ perfusion
- MAP <65 mmHg: Organs may not be receiving enough blood (hypoperfusion)
- MAP <50 mmHg: Critical — organ damage likely

### Pulse Pressure

```
Pulse Pressure = SBP - DBP
```

**Example**: BP = 120/80 → Pulse Pressure = 40 mmHg

**Interpretation**:
- Normal: 30–50 mmHg
- Narrow (<25): Suggests low cardiac output, dehydration, or cardiac tamponade
- Wide (>60): Suggests aortic regurgitation, hyperthyroidism, or arteriosclerosis

### Rate-Pressure Product (RPP)

```
RPP = (Heart Rate × Systolic BP) / 1000
```

**What it measures**: Cardiac workload — how hard the heart is working.
**Example**: HR=80, SBP=120 → RPP = 80×120/1000 = 9.6
**Interpretation**: RPP >12 indicates the heart is under significant stress.

### SpO2 Deficit

```
SpO2 Deficit = 100 - SpO2
```

**Example**: SpO2=94% → Deficit = 6%
**Why**: Larger deficit = less oxygen. Simple transform that makes the feature more intuitive for ML models (higher = worse).

### Temperature Deviation

```
Temperature Deviation = |Temperature - 36.6|
```

**Why absolute value**: Both fever (38.5°C → deviation 1.9) and hypothermia (35.0°C → deviation 1.6) are concerning. The absolute value captures distance from normal regardless of direction.

---

## 5. Data Science & Statistics Fundamentals

### Dataset / DataFrame
A table of data organized in rows (observations/samples) and columns (features/variables). In our project, each row is one vital sign measurement for one patient at one time.

### Feature
A measurable property used as input to a ML model. In our project, features include raw vital signs (HR, SBP, etc.), computed features (Shock Index, MAP), and temporal features (slopes, rolling means). We have 133 features total.

### Label / Target Variable
The output we want the model to predict. In our project: `deterioration_label` = 1 if the patient will deteriorate within 12 hours, 0 otherwise.

### Binary Classification
A ML task where the output is one of two categories: positive (deterioration) or negative (stable). All 5 of our algorithms perform binary classification.

### Class Imbalance
When one class is much more common than the other. In our dataset, only 10.6% of records are positive (deterioration). This is typical in healthcare — most patients are stable most of the time.

### Train/Validation/Test Split
Dividing data into three parts:
- **Training set (70%)**: Used to fit the model's parameters
- **Validation set (15%)**: Used to tune hyperparameters and detect overfitting during training
- **Test set (15%)**: Used ONLY for final evaluation — never seen during training

### Data Leakage
When information from the test set accidentally "leaks" into training, making the model appear better than it really is. We prevent this by splitting at the **patient level** — all records from one patient go into the same split.

### Stratified Split
A split that preserves the class ratio in each subset. If the full dataset has 10.6% positive labels, each split (train/val/test) will also have approximately 10.6% positive labels.

### Overfitting
When a model learns the training data too well, including its noise and peculiarities, and performs poorly on new data. Like a student who memorizes exam answers but cannot solve new problems.

### Underfitting
When a model is too simple to capture the patterns in the data. Like a student who only learns the chapter title but not the content.

### Standard Scaler (Z-Score Normalization)

```
z = (x - μ) / σ
```

Where:
- x = original value
- μ = mean of the feature across training data
- σ = standard deviation of the feature across training data
- z = scaled value (mean=0, std=1)

**Example**: If mean HR = 80, std = 15, then HR=95 → z = (95-80)/15 = 1.0

**Why**: Logistic Regression is sensitive to feature scales. A feature ranging 0–200 (like HR) would dominate a feature ranging 0–1 (like a ratio). Scaling puts all features on equal footing.

### Imputation
Filling in missing values. Our approach: fill missing deltas with 0 (assume no change), use `min_periods=1` in rolling windows (calculate with whatever data is available).

---

## 6. Feature Engineering Techniques

### Rolling Window Statistics
Compute statistics over a sliding window of recent measurements.

**Example**: 12-hour rolling mean of heart rate with 4-hour intervals:
```
Time:  0h    4h    8h    12h   16h   20h
HR:    72    75    78    82    88    95

At 12h: mean of [72, 75, 78] = 75.0   (window covers 0h–12h)
At 16h: mean of [75, 78, 82] = 78.3   (window slides to 4h–16h)
At 20h: mean of [78, 82, 88] = 82.7   (window slides to 8h–20h)
```

**Statistics computed**:
- **Mean**: Average value in window — smooths out noise
- **Std (Standard Deviation)**: Spread of values — high std means unstable vitals
- **Min**: Lowest value in window — captures dips
- **Max**: Highest value in window — captures spikes

**Window sizes**: 4h (1 step), 8h (2 steps), 12h (3 steps) — capturing short, medium, and long-term patterns.

### Delta (First Derivative)

```
Delta = current_value - previous_value
```

**Example**: HR at 8h = 82, HR at 4h = 75 → Delta = +7 bpm

**Meaning**: Positive delta = vital sign is increasing. Negative delta = decreasing. Large absolute delta = rapid change (concerning).

### Cumulative Delta

```
Cumulative Delta = current_value - admission_value
```

**Example**: HR at admission = 72, HR now = 95 → Cum. Delta = +23 bpm

**Meaning**: How far the vital sign has drifted from its baseline since admission.

### Slope (Linear Regression over Window)

```
slope = Σ((xᵢ - x̄)(yᵢ - ȳ)) / Σ((xᵢ - x̄)²)
```

Where x = time index, y = vital sign values.

**What it captures**: The rate of change over a window. Unlike delta (which compares just two points), slope fits a line through multiple points, which is more robust to noise.

**Example**:
```
Time steps: [0, 1, 2]
HR values:  [72, 78, 85]

x̄ = 1, ȳ = 78.33
Numerator: (0-1)(72-78.33) + (1-1)(78-78.33) + (2-1)(85-78.33) = 6.33 + 0 + 6.67 = 13.0
Denominator: (0-1)² + (1-1)² + (2-1)² = 1 + 0 + 1 = 2
Slope = 13.0 / 2 = 6.5 bpm per time step
```

A slope of +6.5 means HR is increasing by ~6.5 bpm every 4 hours — a concerning upward trend.

### Acceleration (Second Derivative)

```
Acceleration = current_delta - previous_delta
```

**Example**: Delta at 8h = +7, Delta at 12h = +12 → Acceleration = +5

**Meaning**: The rate of change is itself increasing — the patient is deteriorating faster and faster. This is an early signal that simple delta might miss.

### Coefficient of Variation (CV)

```
CV = standard_deviation / mean
```

**Example**: In a 12h window, HR mean = 85, HR std = 12 → CV = 12/85 = 0.141

**Meaning**: CV measures relative variability. A CV of 0.14 means heart rate is fluctuating by about 14% of its average — indicating instability. Normal patients have low CV; deteriorating patients often show increasing CV.

### Cyclic Encoding (Sin/Cos)
Time features like "hour of day" are cyclic — hour 23 is close to hour 0, but numerically they're far apart. We encode them as:

```
hour_sin = sin(2π × hour / 24)
hour_cos = cos(2π × hour / 24)
```

This creates a smooth circular representation where hour 23 and hour 1 are close together, as they should be.

---

## 7. Machine Learning — Core Concepts

### Supervised Learning
Learning from labeled examples. We give the model (input features, correct answer) pairs, and it learns the mapping. Our problem: (vital sign features) → (will deteriorate: yes/no).

### Classification vs. Regression
- **Classification**: Predict a category (deterioration yes/no) — our task
- **Regression**: Predict a continuous number (predicted SpO2 value)

### Hyperparameters
Settings chosen BEFORE training that control the model's behavior. Examples: number of trees (n_estimators), tree depth (max_depth), learning rate. These are different from model parameters (which are learned during training).

### Ensemble Methods
Combining multiple models to get better predictions than any single model. Our project uses two types:

**Bagging** (Bootstrap Aggregating): Train multiple models on random subsets of data, then average their predictions. Reduces variance (overfitting). Example: Random Forest, Extra Trees.

**Boosting**: Train models sequentially, where each new model focuses on the errors of previous models. Reduces bias (underfitting). Example: Gradient Boosting, AdaBoost.

### Decision Tree
The building block of all our ensemble models. A tree makes predictions by asking a series of yes/no questions:

```
Is HR > 95?
├── Yes → Is SpO2 < 92?
│         ├── Yes → HIGH RISK (leaf node)
│         └── No  → MEDIUM RISK
└── No  → Is MEWS > 4?
          ├── Yes → MEDIUM RISK
          └── No  → LOW RISK
```

Each internal node splits on one feature at one threshold. Each leaf node gives a prediction.

### Probability Output
Instead of just "yes/no," our models output a probability between 0 and 1. Example: "This patient has a 0.73 (73%) probability of deterioration in 12 hours." This is more useful for clinical decision-making than a binary answer.

### Sigmoid Function

```
σ(x) = 1 / (1 + e^(-x))
```

Converts any real number into a probability between 0 and 1. Used in Logistic Regression and as the deterioration trajectory function in our data generator.

Properties:
- σ(0) = 0.5
- σ(large positive) → 1.0
- σ(large negative) → 0.0
- Smooth, differentiable (important for gradient-based optimization)

### Loss Function
A mathematical function that measures how wrong the model's predictions are. Training = minimizing the loss function.

**Binary Cross-Entropy (Log Loss)** — used by Logistic Regression and Gradient Boosting:

```
L = -[y × log(p) + (1-y) × log(1-p)]
```

Where y = true label (0 or 1), p = predicted probability.

- If y=1 and p=0.9: L = -[1×log(0.9)] = 0.105 (small loss — good prediction)
- If y=1 and p=0.1: L = -[1×log(0.1)] = 2.303 (large loss — bad prediction)

### Gradient Descent
An optimization algorithm that minimizes the loss function by iteratively adjusting parameters in the direction that reduces loss the most.

```
parameter_new = parameter_old - learning_rate × gradient
```

The gradient tells us the direction of steepest increase; we go in the opposite direction (downhill) to reduce loss.

### Learning Rate (η)
Controls how big each step is during gradient descent. In our Gradient Boosting model, η = 0.05.

- Too large (η = 1.0): Steps overshoot the minimum, model oscillates
- Too small (η = 0.001): Training takes forever
- Just right (η = 0.05): Steady convergence to good solution

### Regularization
Techniques to prevent overfitting by penalizing model complexity:

**L1 (Lasso)**: Adds |w| to loss → pushes some weights to exactly 0 (feature selection)
**L2 (Ridge)**: Adds w² to loss → pushes all weights toward 0 (weight decay)

In our Logistic Regression, C=1.0 controls L2 regularization. Smaller C = more regularization.

### Class Weight = "Balanced"
Automatically adjusts the loss function to weight rare classes more heavily:

```
weight_positive = n_total / (2 × n_positive)
weight_negative = n_total / (2 × n_negative)
```

With 10.6% positive rate: positive weight ≈ 4.7, negative weight ≈ 0.53. This means each missed deterioration case "hurts" 9x more than a false alarm during training.

---

## 8. The 5 Algorithms (In Depth)

### Algorithm 1: Logistic Regression

**Type**: Linear classifier

**How it works**:
1. Compute a weighted sum of all features: z = w₁x₁ + w₂x₂ + ... + w₁₃₃x₁₃₃ + b
2. Pass through sigmoid: p = σ(z) = 1/(1+e^(-z))
3. If p ≥ 0.5 → predict "deterioration"

**Training**: Find weights w that minimize log-loss using L-BFGS optimization (a quasi-Newton method that approximates the Hessian matrix for faster convergence).

**Strengths**: Fast, interpretable (each weight shows feature importance), well-calibrated probabilities.
**Weaknesses**: Can only learn linear decision boundaries — cannot capture non-linear patterns like "HR between 60–100 is normal, but <40 or >130 is critical."

**Our result**: AUC-ROC = 0.8450 (baseline)

### Algorithm 2: Random Forest

**Type**: Bagging ensemble of decision trees

**How it works** (Breiman, 2001):
1. Create 200 bootstrap samples (random sampling WITH replacement from training data)
2. For each sample, grow a decision tree:
   - At each split, consider only √133 ≈ 12 random features (not all 133)
   - Choose the feature and threshold that best separates the classes (using Gini impurity)
   - Grow tree to max_depth=10
3. Final prediction: average probability from all 200 trees

**Gini Impurity** (split quality metric):
```
Gini = 1 - p₁² - p₀²
```
Where p₁ = proportion of positive class, p₀ = proportion of negative class. Gini = 0 means perfect purity (all one class). The algorithm chooses splits that maximize Gini reduction.

**Strengths**: Handles non-linearity, robust to overfitting, provides feature importance, works well with default settings.
**Weaknesses**: Large model size (200 trees stored in memory), can struggle with imbalanced data without class weighting.

**Our result**: AUC-ROC = 0.8732

### Algorithm 3: Gradient Boosting (GBM) — BEST MODEL

**Type**: Sequential boosting ensemble (Friedman, 2001)

**How it works** step by step:
1. **Initialize**: F₀(x) = log(p/(1-p)) where p = base rate of deterioration (0.106)
   - F₀ = log(0.106/0.894) = -2.13

2. **For each round m = 1, 2, ..., 200**:
   a. Compute pseudo-residuals for every sample:
      ```
      rᵢ = yᵢ - σ(Fₘ₋₁(xᵢ))
      ```
      These are the "errors" — the gap between the true label and current prediction.

   b. Fit a regression tree hₘ to these residuals (max_depth=5).

   c. Compute optimal leaf values using a Newton step.

   d. Update the model:
      ```
      Fₘ(x) = Fₘ₋₁(x) + η × hₘ(x)     where η = 0.05 (learning rate)
      ```

3. **Final prediction**: P(deterioration) = σ(F₂₀₀(x))

**Key hyperparameters**:
- `n_estimators=200`: Number of boosting rounds (trees)
- `max_depth=5`: Each tree can have at most 5 levels of splits
- `learning_rate=0.05`: Shrinkage — small steps prevent overfitting
- `subsample=0.8`: Each tree sees only 80% of data (stochastic gradient boosting)
- `min_samples_split=5`: A node needs at least 5 samples to be split further

**Why it wins**: Sequential correction allows the model to progressively learn subtle deterioration patterns that earlier trees missed. The gradient-based approach directly optimizes the classification loss.

**Our result**: AUC-ROC = 0.8837 (best)

### Algorithm 4: Extra Trees (Extremely Randomized Trees)

**Type**: Randomized ensemble (Geurts et al., 2006)

**How it differs from Random Forest**:
| Aspect | Random Forest | Extra Trees |
|--------|--------------|-------------|
| Training data | Bootstrap sample (with replacement) | Full dataset |
| Split selection | Best split among random features | Random split among random features |
| Variance | Reduced by bagging | Even more reduced by random splits |
| Bias | Lower | Slightly higher |
| Training speed | Slower (finds best splits) | Faster (random splits) |

**Why it's useful**: The extra randomness makes it more robust on noisy data. If vital signs have measurement errors, Extra Trees may handle this better than Random Forest.

**Our result**: AUC-ROC = 0.8721

### Algorithm 5: AdaBoost (Adaptive Boosting)

**Type**: Adaptive boosting with weak learners (Freund & Schapire, 1997)

**How it works**:
1. **Initialize**: Give each training sample equal weight wᵢ = 1/N

2. **For each round m = 1, 2, ..., 150**:
   a. Train a "weak learner" (decision stump, max_depth=2) on weighted samples.

   b. Compute weighted error:
      ```
      errₘ = Σ(wᵢ × I(yᵢ ≠ hₘ(xᵢ))) / Σ(wᵢ)
      ```

   c. Compute learner weight:
      ```
      αₘ = 0.5 × ln((1 - errₘ) / errₘ)
      ```
      Better learners get higher α.

   d. Update sample weights:
      ```
      wᵢ = wᵢ × exp(-αₘ × yᵢ × hₘ(xᵢ))
      ```
      Misclassified samples get HIGHER weight → next learner focuses on them.

3. **Final prediction**: H(x) = sign(Σ αₘ × hₘ(x))

**Key insight**: AdaBoost automatically focuses on the hardest cases — patients at the borderline between stable and deteriorating. This is clinically valuable because borderline cases are where early warning matters most.

**Our result**: AUC-ROC = 0.8610

---

## 9. Evaluation Metrics & Formulas

### Confusion Matrix
A 2×2 table summarizing all predictions:

```
                    Predicted
                 Negative  Positive
Actual Negative    TN        FP
Actual Positive    FN        TP
```

- **TP (True Positive)**: Patient will deteriorate, model correctly predicted deterioration
- **TN (True Negative)**: Patient is stable, model correctly predicted stable
- **FP (False Positive)**: Patient is stable, but model incorrectly predicted deterioration (false alarm)
- **FN (False Negative)**: Patient will deteriorate, but model missed it (the dangerous error)

### Accuracy

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

**Problem with accuracy**: With 89.4% negative samples, a model that ALWAYS predicts "stable" gets 89.4% accuracy but catches ZERO deteriorations. This is why accuracy alone is misleading for imbalanced data.

### Precision (Positive Predictive Value)

```
Precision = TP / (TP + FP)
```

**In plain English**: "Of all patients the model flagged as deteriorating, what percentage actually deteriorated?"

**Our Gradient Boosting**: Precision = 0.93 → 93% of alerts are real deteriorations (very low false alarm rate).

### Recall (Sensitivity / True Positive Rate)

```
Recall = TP / (TP + FN)
```

**In plain English**: "Of all patients who actually deteriorated, what percentage did the model catch?"

**Our Gradient Boosting**: Recall = 0.40 → catches 40% of deteriorations. This is the metric we most want to improve.

### Specificity (True Negative Rate)

```
Specificity = TN / (TN + FP)
```

**In plain English**: "Of all stable patients, what percentage did the model correctly leave alone?"

**Our Gradient Boosting**: Specificity = 0.9963 → only 0.37% of stable patients get false alarms.

### F1 Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**What it is**: The harmonic mean of precision and recall. It's high only when BOTH precision and recall are high. Range: 0 (worst) to 1 (best).

**Why harmonic mean instead of arithmetic mean**: The harmonic mean penalizes imbalance. If precision=1.0 and recall=0.01, arithmetic mean = 0.505 (looks okay), but F1 = 0.02 (correctly shows the model is terrible at catching positives).

### AUC-ROC (Area Under the Receiver Operating Characteristic Curve)

**ROC Curve**: Plots True Positive Rate (Recall) vs. False Positive Rate (1 - Specificity) at every possible decision threshold.

**AUC-ROC**: The area under this curve. Range: 0.5 (random guessing) to 1.0 (perfect).

**Interpretation**:
- 0.5: Model is no better than flipping a coin
- 0.7–0.8: Acceptable discrimination
- 0.8–0.9: Good discrimination
- 0.9–1.0: Excellent discrimination
- **Our best: 0.8837 = Good**

**Probabilistic interpretation**: If you randomly select one deteriorating patient and one stable patient, the model will assign a higher risk score to the deteriorating patient 88.37% of the time.

### AUC-PR (Average Precision / Area Under Precision-Recall Curve)

**PR Curve**: Plots Precision vs. Recall at every threshold.

**Why it matters more than AUC-ROC for imbalanced data**: AUC-ROC can look good even when the model is poor at finding the rare positive class (because TN dominates). AUC-PR focuses entirely on how well the model identifies positives.

**Our best (Gradient Boosting)**: AUC-PR = 0.6539

### Calibration
**What**: Whether predicted probabilities match actual frequencies.

**Example of good calibration**: Among all patients the model gives ~30% risk, approximately 30% actually deteriorate.

**Example of poor calibration**: Model says 30% risk, but only 5% actually deteriorate → model is overconfident.

**Calibration curve**: Plot predicted probability (x-axis) vs. observed frequency (y-axis). A perfectly calibrated model follows the diagonal line.

---

## 10. Visualization & Chart Types

### ROC Curve
Plots sensitivity vs. (1-specificity) at all thresholds. Higher curve = better model. The diagonal line represents random guessing. Our chart overlays all 5 models for comparison.

### Precision-Recall Curve
Plots precision vs. recall at all thresholds. More informative than ROC for imbalanced data. Higher curve = better model. A horizontal line at y=0.106 represents the baseline (predicting all positive).

### Confusion Matrix Heatmap
A color-coded 2×2 grid showing TP, TN, FP, FN counts. Darker colors = higher counts. We show one heatmap per model side by side.

### Feature Importance Bar Chart
Horizontal bars showing which features the model relies on most. Taller bars = more important features. Helps explain WHY the model makes certain predictions.

### Vital Signs Time Series
Line plots showing vital sign values over time for one normal patient and one deteriorating patient. Visually demonstrates the difference the ML model is trying to detect.

### Calibration Curve (Reliability Diagram)
Plots predicted probability vs. actual frequency. Points on the diagonal = well calibrated. Points above = model underestimates risk. Points below = model overestimates risk.

### Box Plot
Shows the distribution of a variable: median (center line), interquartile range (box), whiskers (1.5 × IQR), and outliers (dots). We use box plots for vital sign distributions.

### Histogram
Bars showing the frequency of values in ranges (bins). We use histograms for MEWS score distribution and age distribution.

---

## 11. Software & Tools

### Python
The programming language used for the entire project. Version 3.9+.

### scikit-learn (sklearn)
The ML library providing all 5 algorithms, evaluation metrics, data splitting, and preprocessing. The most widely used ML library in Python.

### NumPy
Library for numerical computing. Provides arrays, mathematical functions, and random number generation. The foundation under pandas and scikit-learn.

### Pandas
Library for data manipulation. Provides DataFrames (tables), groupby operations, rolling windows, and CSV reading/writing.

### Matplotlib
The base plotting library for Python. Creates static charts (PNG files). All our visualizations use matplotlib.

### Seaborn
Built on top of matplotlib. Provides higher-level statistical plotting functions like heatmaps (used for confusion matrices).

### YAML
A human-readable configuration file format. Our `config.yaml` stores all hyperparameters so you can change settings without editing code.

### Joblib
Library for saving and loading Python objects to disk. We use it to serialize trained models as `.pkl` files.

### Flask
A lightweight web framework for Python. Mentioned in our project as the basis for building a real-time dashboard (future work).

### SHAP (SHapley Additive exPlanations)
A method for explaining individual predictions. Based on game theory (Shapley values). Shows how each feature pushed the prediction toward positive or negative for a specific patient.

---

## 12. Mathematical Notation Reference

| Symbol | Meaning |
|--------|---------|
| x | Input feature value |
| y | True label (0 or 1) |
| ŷ | Predicted label |
| p | Predicted probability |
| w | Model weight/parameter |
| b | Bias term (intercept) |
| η | Learning rate (eta) |
| σ(x) | Sigmoid function: 1/(1+e^(-x)) |
| Σ | Summation (add up all terms) |
| μ | Mean (average) |
| σ | Standard deviation |
| log | Natural logarithm (ln) |
| \|x\| | Absolute value of x |
| e | Euler's number ≈ 2.71828 |
| π | Pi ≈ 3.14159 |
| N | Total number of samples |
| n | Number of a subset |
| F(x) | Model's prediction function |
| h(x) | Individual tree's prediction |
| α | Learner weight (in AdaBoost) |
| I(condition) | Indicator function: 1 if condition is true, 0 otherwise |
| ∈ | "belongs to" / "is an element of" |
| ≥, ≤ | Greater/less than or equal to |
| argmax | The value that maximizes a function |

---

## 13. Acronyms Quick Reference

| Acronym | Full Form |
|---------|-----------|
| AI | Artificial Intelligence |
| ML | Machine Learning |
| DL | Deep Learning |
| AUC | Area Under the Curve |
| ROC | Receiver Operating Characteristic |
| PR | Precision-Recall |
| TP/TN/FP/FN | True Positive / True Negative / False Positive / False Negative |
| MEWS | Modified Early Warning Score |
| NEWS | National Early Warning Score |
| EWS | Early Warning System |
| HR | Heart Rate |
| SBP | Systolic Blood Pressure |
| DBP | Diastolic Blood Pressure |
| RR | Respiratory Rate |
| SpO2 | Peripheral Oxygen Saturation |
| MAP | Mean Arterial Pressure |
| SI | Shock Index |
| RPP | Rate-Pressure Product |
| GBM | Gradient Boosting Machine |
| RF | Random Forest |
| LR | Logistic Regression |
| ET | Extra Trees |
| CV | Coefficient of Variation (in feature context) / Cross-Validation (in evaluation context) |
| OLS | Ordinary Least Squares |
| ICU | Intensive Care Unit |
| RRT | Rapid Response Team |
| ADT | Admission-Discharge-Transfer |
| HIS | Hospital Information System |
| EHR | Electronic Health Record |
| BHXH | Bảo hiểm xã hội (Vietnam Social Health Insurance) |
| ICD-10 | International Classification of Diseases, 10th Revision |
| ASA | American Society of Anesthesiologists |
| UMC HCMC | University Medical Center Ho Chi Minh City |
| NLP | Natural Language Processing |
| LLM | Large Language Model |
| SHAP | SHapley Additive exPlanations |
| API | Application Programming Interface |
| CSV | Comma-Separated Values |
| JSON | JavaScript Object Notation |
| YAML | YAML Ain't Markup Language |
| PKL | Pickle (Python serialization format) |
| bpm | beats per minute |
| mmHg | millimeters of mercury |
| °C | degrees Celsius |

---

*Created for VitalSignsAI Graduate Thesis Project — UMC HCMC, March 2026.*
*Designed to bring any new student from zero knowledge to full understanding of every concept in the project.*
