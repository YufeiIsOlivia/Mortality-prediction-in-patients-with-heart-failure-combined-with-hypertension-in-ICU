# ICU Mortality Prediction for Heart Failure with Hypertension

Interpretable machine learning for **28-day in-hospital mortality** in ICU patients with **heart failure (HF) combined with hypertension**, built on the MIMIC-IV database.

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Key Results](#-key-results)
- [Data & Cohort](#-data--cohort)
- [Features](#-features)
- [Data Preprocessing](#-data-preprocessing)
- [Modeling](#-modeling)
- [Results](#-results)
- [Interpretability (SHAP)](#-interpretability-shap)
- [Discussion](#-discussion)
- [Limitations & Future Work](#-limitations--future-work)
- [How to Reproduce](#-how-to-reproduce)
- [Repository Structure](#-repository-structure)
- [Team](#-team)
- [References](#-references)

## 📋 Project Overview

### Background

- **Cardiovascular disease accounts for 30–40% of ICU admissions.** Patients with both HF and hypertension are a large subset with higher mortality, longer ICU stays, and heavier resource use.
- **ICU data is complex.** Clinicians must combine vitals, labs, treatments, and history quickly, often beyond what a person can process at the bedside.
- **Existing tools fall short.** General severity scores such as SOFA and SAPS may miss what matters for HF with hypertension, and many ML models are black boxes that clinicians can't act on.

### Objective

Develop an **interpretable** ML model that predicts 28-day in-hospital mortality for ICU patients with HF and hypertension, giving clinicians both an accurate risk estimate and the reasons behind it.

### Benchmark

We build on Peng et al. (2022), *Interpretable machine learning for 28-day all-cause in-hospital mortality prediction in critically ill patients with heart failure combined with hypertension* ([Frontiers in Cardiovascular Medicine](https://doi.org/10.3389/fcvm.2022.994359)). They compared MLP, neural network, Random Forest, Naive Bayes, and Logistic Regression on MIMIC-IV and eICU, and their best model reached a **ROC-AUC of 0.764**.

**Target variable:** `hospital_expire_flag` (1 = died in hospital, 0 = survived)

## 🏆 Key Results

| | Benchmark paper | This project |
|---|---|---|
| Best model | Neural Network | **Random Forest** |
| ROC-AUC | 0.764 | **0.886** |
| 95% CI | – | **0.852–0.919** (bootstrapped) |
| Features | 22 | 33 |

- **+0.12 ROC-AUC** over the benchmark, mainly from new clinical features and systematic hyperparameter tuning
- **SHAP explanations** show which clinical signals drive each patient's risk

## 📊 Data & Cohort

**Source:** [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/) (Johnson et al., 2023), a de-identified electronic health record database of ICU admissions at Beth Israel Deaconess Medical Center.

### Patient Selection

```
Patients diagnosed with heart failure                       n = 13,786
  └─ Keep only the first ICU admission per patient          (0 excluded)
      └─ Exclude:
           • Patients without hypertension                  n = 8,801
           • ICU stay < 24 hours or > 28 days               n = 1,097
           • Severe liver disease                           n = 73
           • More than 30% of data missing                  n = 14
          └─ Final cohort                                   n = 3,748
               ├─ Died within 28 days                       n = 503  (13.4%)
               └─ Survived 28 days                          n = 3,245 (86.6%)
```

### Cohort Comparison

| | Benchmark paper | This project |
|---|---|---|
| Total patients | 3,458 | 3,748 |
| Deaths | 459 | 503 |
| Survivors | 2,999 | 3,245 |

The outcome is **imbalanced** (about 1 death for every 6.5 survivors), which shapes the modeling choices below.

## 🧬 Features

We extracted **33 features**, compared with 22 in the benchmark paper; **17 overlap** with the paper (marked ✓).

| Category | Features |
|---|---|
| **Vital signs** | Heart rate ✓, SpO₂ ✓, systolic blood pressure ✓, diastolic blood pressure ✓, respiratory rate ✓, temperature ✓ |
| **Laboratory values** | PaCO₂, PaO₂ (arterial O₂ pressure), serum creatinine ✓, lactate, sodium ✓, potassium ✓, BUN ✓, WBC ✓, hemoglobin ✓, pH ✓ |
| **Treatments & medications** | Diuretics (e.g., furosemide), IV fluids, vasopressors |
| **Demographics** | Gender ✓, age ✓, ethnicity ✓ |
| **ICU stay** | Total length of stay |
| **Medical history & complications** | Diabetes ✓, chronic kidney disease (CKD), COPD, cardiovascular history, left ventricular hypertrophy (LVH), pulmonary hypertension, ARDS severity, sepsis, septic shock, cardiogenic shock |

**New feature groups vs. the paper:** treatments and medications, length of stay, and most of the medical history and complication flags. These turned out to be among the most useful signals.

We also explored scores and procedures (APACHE II, SOFA, mechanical ventilation, ECMO, dialysis, and others; see `feature_sheet.xlsx`), but dropped those with too little data in this cohort.

## 🔧 Data Preprocessing

Implemented in `Data_cleaning.ipynb`:

1. **Column cleanup:** dropped the index column and standardized column names (lowercase, underscores)
2. **Missing columns:** dropped columns with more than 50% missing values (steps 1–2 take the data from 45 to 36 columns)
3. **Imputation:** filled remaining missing numerical values with the column mean
4. **Encoding:** label-encoded categorical variables (gender, ethnicity)
5. **Deduplication:** removed duplicate rows
6. **Scaling:** applied StandardScaler, then MinMaxScaler, to numerical features (binary flags left unchanged)
7. **Exploratory analysis:** outcome distribution, box plots of key labs (lactate, sodium, potassium, BUN, creatinine) by outcome, and a correlation heatmap
8. **Train/test split:** 80% / 20%, stratified by outcome (2,998 training and 750 test patients)

## 🤖 Modeling

Implemented in `Model with shap.ipynb`.

### Models Compared

| Model | Configuration |
|---|---|
| Logistic Regression | `class_weight='balanced'`, `max_iter=1000` |
| Linear Regression | Predictions thresholded at 0.5 (baseline) |
| Random Forest | `class_weight='balanced'`, tuned (see below) |
| Gradient Boosting | 100 trees, learning rate 0.1, max depth 3 |
| XGBoost | 100 trees, learning rate 0.1, max depth 3 |
| Gaussian Naive Bayes | Default |
| K-Nearest Neighbors | k = 5, Euclidean distance |
| Neural Network | Dense 64 → Dropout 0.3 → Dense 32 → Dropout 0.3 → sigmoid; Adam (lr 0.001), 30 epochs |

### Handling Class Imbalance

We first tried **SMOTE** oversampling, but it **lowered ROC-AUC by about 2%**, likely because synthetic samples didn't reflect real patient patterns. We switched to `class_weight='balanced'`, which makes the model weigh the minority (death) class more heavily without creating synthetic patients.

### Random Forest Tuning

All searches used 5-fold cross-validation, optimizing ROC-AUC.

| Stage | Search | Features | Test ROC-AUC | Bootstrapped ROC-AUC (95% CI) |
|---|---|---|---|---|
| 1. Baseline | None (100 trees) | 35 | 0.865 | 0.865 (0.828–0.900) |
| 2. Grid search | 324 combinations: trees, depth, min split, min leaf, max features | 35 | 0.881 | **0.887 (0.852–0.919)** |
| 3. Randomized search | 50 combinations from a wider grid | 35 | – | 0.886 (0.850–0.915) |
| 4. Feature selection + grid search | Dropped ARDS severity, LVH, septic shock, cardiogenic shock | 31 | 0.881 | – |

Feature selection kept ROC-AUC steady but made the model much better at catching deaths: **recall on the death class rose from 0.21 to 0.37**, and its F1 from 0.33 to 0.48.

### Evaluation

- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, and confusion matrix
- **Confidence intervals:** 1,000 bootstrap resamples of the test set, with the 2.5th and 97.5th percentiles as the 95% CI for ROC-AUC
- **ROC curves** plotted to compare how well each model separates the two classes

## 📈 Results

### All Models (test set, n = 750)

| Model | Accuracy | ROC-AUC | 95% CI (ROC-AUC) | Precision (death) | Recall (death) | F1 (death) |
|---|---|---|---|---|---|---|
| **Random Forest (grid search, 35 features)** | **0.89** | **0.886** | **(0.852, 0.919)** | 0.84 | 0.21 | 0.33 |
| Random Forest (feature selection, 31 features) | 0.89 | 0.881 | – | 0.71 | 0.37 | 0.48 |
| XGBoost | 0.90 | 0.879 | (0.843, 0.912) | 0.78 | 0.38 | 0.51 |
| Gradient Boosting | 0.90 | 0.876 | (0.836, 0.912) | 0.72 | 0.38 | 0.49 |
| Linear Regression | 0.87 | 0.825 | (0.781, 0.866) | 0.56 | 0.05 | 0.09 |
| Logistic Regression | 0.75 | 0.796 | (0.753, 0.840) | 0.31 | 0.73 | 0.44 |
| Gaussian Naive Bayes | 0.16 | 0.736 | (0.677, 0.792) | 0.14 | 0.99 | 0.24 |
| Neural Network | 0.87 | 0.664 | – | 0.00 | 0.00 | 0.00 |
| K-Nearest Neighbors | 0.86 | 0.569 | – | 0.27 | 0.04 | 0.07 |
| *Benchmark paper (best)* | – | *0.764* | – | – | – | – |

### Confusion Matrices (selected models)

| Model | True negatives | False positives | False negatives | True positives |
|---|---|---|---|---|
| Random Forest (tuned, 31 features) | 634 | 15 | 64 | 37 |
| XGBoost | 638 | 11 | 63 | 38 |
| Gradient Boosting | 634 | 15 | 63 | 38 |
| Logistic Regression | 486 | 163 | 27 | 74 |

### Champion Model: Random Forest

Random Forest is the champion on ROC-AUC (**0.886**), which measures how well a model ranks high-risk patients above low-risk ones, regardless of the cutoff. That ranking matters most for triage. The three tree ensembles (Random Forest, XGBoost, Gradient Boosting) perform within each other's confidence intervals.

## 🔍 Interpretability (SHAP)

We applied SHAP (`TreeExplainer`) to the tuned Random Forest to explain predictions, both across the cohort (summary plot) and for each patient.

**Top predictors** (from feature importance and SHAP):

1. **Arterial O₂ pressure:** oxygenation and respiratory failure
2. **Total length of stay:** illness severity and complications
3. **WBC:** infection and inflammation
4. **BUN:** kidney function and cardiorenal syndrome
5. **Lactate:** tissue hypoperfusion and shock
6. **Systolic blood pressure:** hemodynamic stability
7. **Serum creatinine, respiratory rate, sodium, temperature:** supporting markers of organ function and stability

These match known clinical risk factors for HF patients, which supports trusting the model's reasoning.

## 💡 Discussion

- **Why we outperform the benchmark:** we added new feature groups (medical history, complications, treatments and medications, and length of stay) and tuned hyperparameters with grid search.
- **Tree ensembles win:** Random Forest, XGBoost, and Gradient Boosting all beat the benchmark by more than 0.11 ROC-AUC, capturing non-linear interactions between labs, vitals, and comorbidities.
- **SMOTE hurt:** oversampling reduced ROC-AUC by about 2%; class weighting handled the imbalance better.
- **The accuracy–recall trade-off:** Logistic Regression has the lowest accuracy among the strong models (0.75) but the highest useful recall (0.73), catching 74 of 101 deaths. In a clinical setting where missing a death is costly, a lower decision threshold on the Random Forest could improve recall in the same way.
- **The neural network overfit:** with about 3,000 training patients, it predicted every patient as a survivor.

## ⚠️ Limitations & Future Work

- **Single-center data:** MIMIC-IV comes from one hospital system. External validation (for example on eICU, as in the benchmark paper) would test generalization.
- **Recall on deaths:** at the default 0.5 threshold, the champion model catches 37% of deaths. Threshold tuning, cost-sensitive learning, or precision–recall optimization could prioritize sensitivity.
- **Static features:** we used aggregated values per stay. Time-series models (for example RNNs) could capture how a patient's condition changes.
- **Simple imputation:** mean imputation may hide informative missingness. Model-based imputation is worth testing.

## 🔁 How to Reproduce

1. **Get data access:** MIMIC-IV requires credentialed access through [PhysioNet](https://physionet.org/content/mimiciv/), including CITI training and a signed data use agreement.
2. **Extract the cohort:** apply the patient selection criteria above and pull the features listed in `feature_sheet.xlsx`.
3. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn xgboost tensorflow shap matplotlib seaborn
   ```
4. **Run the notebooks in order:**
   1. `Data_cleaning.ipynb` (cleaning, encoding, scaling, EDA)
   2. `Model with shap.ipynb` (training, tuning, evaluation, SHAP)

## 📁 Repository Structure

| File | Description |
|---|---|
| `Data_cleaning.ipynb` | Data cleaning, encoding, scaling, and exploratory visualizations |
| `Model with shap.ipynb` | Model training, hyperparameter tuning, evaluation, bootstrapped CIs, and SHAP analysis |
| `feature_sheet.xlsx` | Feature extraction sheet, comparing features with the benchmark paper and noting data availability |
| `Final-Report.pdf` | Final presentation slides |
| `Prelim-Pre.pdf` | Preliminary presentation slides |

## 👥 Team

Yufei (Olivia) Wu, Xuanzhou Fan, Linna He, Yuze Ouyang, Yutong Li

*Information Retrieval and Data Science, University of Southern California, 2024*

## 📚 References

- Peng, S., Huang, J., Deng, J., et al. (2022). Interpretable machine learning for 28-day all-cause in-hospital mortality prediction in critically ill patients with heart failure combined with hypertension: A retrospective cohort study based on MIMIC-IV and eICU databases. *Frontiers in Cardiovascular Medicine*, 9, 994359. https://doi.org/10.3389/fcvm.2022.994359
- Johnson, A. E. W., Bulgarelli, L., Shen, L., et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1. https://doi.org/10.1038/s41597-022-01899-x
