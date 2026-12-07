# ICU Mortality Prediction for Heart Failure with Hypertension

## 📋 Project Overview

This project builds an interpretable machine learning model that predicts in-hospital mortality for ICU patients with **heart failure (HF) combined with hypertension**, using the MIMIC-IV database.

Cardiovascular disease accounts for 30–40% of ICU admissions, and patients with both HF and hypertension face higher mortality, longer ICU stays, and heavier resource use. General severity scores such as SOFA and SAPS may miss what matters for this group, and many ML models are hard for clinicians to interpret. Our goal was to build a model that is both **more accurate** and **explainable**.

Our work builds on Peng et al. (2022), *Interpretable machine learning for 28-day all-cause in-hospital mortality prediction in critically ill patients with heart failure combined with hypertension* ([Frontiers in Cardiovascular Medicine](https://doi.org/10.3389/fcvm.2022.994359)). Their best model reached a ROC-AUC of 0.764.

**Target variable:** `hospital_expire_flag` (1 = died in hospital, 0 = survived)

## 🏆 Key Results

- **Champion model:** Random Forest with a **ROC-AUC of 0.886** (bootstrapped 95% CI: 0.852–0.919)
- **+0.12 ROC-AUC** over the benchmark paper's best model (0.764)
- SHAP analysis identifies the main drivers of mortality risk, keeping predictions transparent for clinicians

## 📊 Data

- **Source:** [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/), a de-identified ICU electronic health record database
- **Cohort:** ICU patients with heart failure and hypertension

| | Benchmark paper | This project |
|---|---|---|
| Total patients | 3,458 | 3,748 |
| Deaths | 459 | 503 |
| Survivors | 2,999 | 3,245 |
| Features | 22 | 33 (17 overlap with the paper) |

### Feature Categories

- **Demographics:** age, gender, ethnicity
- **Lab results:** lactate, sodium, potassium, BUN, WBC, hemoglobin, creatinine, pH, PaCO₂, arterial O₂ pressure
- **Vital signs:** systolic and diastolic blood pressure, heart rate, respiratory rate, SpO₂, temperature
- **Treatments and medications:** vasopressors, IV fluids, diuretics
- **Medical history and complications (new vs. the paper):** diabetes, chronic kidney disease (CKD), COPD, cardiovascular history, left ventricular hypertrophy (LVH), pulmonary hypertension, ARDS severity, sepsis, septic shock, cardiogenic shock
- **Utilization (new vs. the paper):** total length of stay

## 🔧 Data Preprocessing

1. Dropped columns with more than 50% missing values
2. Imputed remaining missing numerical values with the column mean
3. Label-encoded categorical variables (gender, ethnicity)
4. Removed duplicate rows
5. Scaled numerical features (StandardScaler, then MinMaxScaler)
6. Split into 80% training and 20% test sets, stratified by outcome

## 🤖 Modeling

### Models Compared

Logistic Regression, Linear Regression (thresholded), Random Forest, Gradient Boosting, XGBoost, Gaussian Naive Bayes, K-Nearest Neighbors, and a feed-forward Neural Network.

### Approach

- **Hyperparameter tuning:** grid search and randomized search with 5-fold cross-validation
- **Class imbalance:** used `class_weight='balanced'` instead of SMOTE, because SMOTE lowered ROC-AUC by about 2%
- **Feature selection:** removed four low-value flags (ARDS severity, LVH, septic shock, cardiogenic shock) for the final model
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, and a bootstrapped (1,000 iterations) 95% confidence interval for ROC-AUC

### Results

| Model | Accuracy | ROC-AUC | 95% CI (ROC-AUC) |
|---|---|---|---|
| **Random Forest (tuned)** | **0.89** | **0.886** | **(0.852, 0.919)** |
| XGBoost | 0.90 | 0.879 | (0.843, 0.912) |
| Gradient Boosting | 0.90 | 0.876 | (0.836, 0.912) |
| Linear Regression | 0.87 | 0.825 | (0.781, 0.866) |
| Logistic Regression | 0.75 | 0.796 | (0.753, 0.840) |
| Gaussian Naive Bayes | 0.16 | 0.736 | (0.677, 0.792) |
| *Benchmark paper (best model)* | – | *0.764* | – |

### Champion Model: Random Forest

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    max_features='sqrt',
    min_samples_leaf=1,
    min_samples_split=10,
    class_weight='balanced',
    random_state=42,
)
```

## 🔍 Interpretability (SHAP)

We used SHAP (`TreeExplainer`) on the champion Random Forest to explain each prediction. The most influential features include **arterial O₂ pressure, total length of stay, WBC, BUN, lactate, and systolic blood pressure**, which are clinically meaningful markers of oxygenation, infection, kidney function, and perfusion.

## 💡 Discussion

- **Why we outperform the benchmark:** we added medical history, complications, and length of stay as new features, and tuned hyperparameters with grid search.
- **SMOTE did not help:** oversampling reduced ROC-AUC by about 2%. Class weighting was a better way to handle the imbalance.
- **Neural networks overfit:** on this dataset size, the neural network predicted every patient as a survivor, so tree-based ensembles were the better fit.

## 📁 Repository Structure

| File | Description |
|---|---|
| `Data_cleaning.ipynb` | Data cleaning, encoding, scaling, and exploratory visualizations |
| `Model with shap.ipynb` | Model training, tuning, evaluation, and SHAP analysis |
| `feature_sheet.xlsx` | Feature list and definitions |
| `Final-Report.pdf` | Final presentation slides |
| `Prelim-Pre.pdf` | Preliminary presentation slides |

## 👥 Team

Yufei (Olivia) Wu, Xuanzhou Fan, Linna He, Yuze Ouyang, Yutong Li

## 📚 References

- Peng, S., et al. (2022). Interpretable machine learning for 28-day all-cause in-hospital mortality prediction in critically ill patients with heart failure combined with hypertension. *Frontiers in Cardiovascular Medicine*, 9, 994359. https://doi.org/10.3389/fcvm.2022.994359
- Johnson, A. E. W., et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1. https://doi.org/10.1038/s41597-022-01899-x
