# Merging Loan-Level and Macroeconomic Data for Recession-Aware Credit Risk Modeling

## Interactive React dashboard

A responsive research dashboard is available in `frontend/`. It reads the current CSV results and generated figures directly from `reports/`.

```powershell
cd frontend
npm install
npm run dev
```

Use `npm run build` to generate the deployable production bundle in `frontend/dist`.

## Stage 2: Model Training, Chronological Evaluation & Macroeconomic Lift Analysis

### Project Overview
This repository contains the end-to-end machine learning modeling and empirical evaluation pipeline for our university research project:
> **"Merging Loan-Level and Macroeconomic Data for Recession-Aware Credit Risk Modeling"**

The project combines **LendingClub loan-level data (2007–2017)** with macroeconomic indicators from the **World Bank World Development Indicators (WDI)** to evaluate whether adding macroeconomic conditions improves loan default prediction across changing economic cycles.

---

### Project Structure
```text
credit-risk-project/
│
├── data/
│   ├── raw/
│   │   ├── lendingclub.csv                 # Raw accepted loans dataset (2,260,701 rows, 1.60 GB)
│   │   └── world_bank_wdi.csv               # Raw World Bank WDI indicators (wide format)
│   │
│   └── processed/
│       ├── lendingclub_clean.csv            # Cleaned loan-level dataset (1,289,032 rows, 212 MB)
│       ├── wdi_clean.csv                    # Clean annual macroeconomic table (2007-2017, 6 cols)
│       ├── merged_credit_risk.csv           # Full merged dataset (1,289,032 rows x 31 cols, 293 MB)
│       ├── modeling_dataset_500k.csv        # Final 500k modeling dataset (499,999 rows, 119 MB)
│       ├── train.csv                        # Chronological training split (2007–2014, 174,961 rows)
│       ├── validation.csv                   # Chronological validation split (2015–2016, 259,361 rows)
│       └── test.csv                         # Chronological out-of-time test split (2017, 65,677 rows)
│
├── models/                                  # Trained models and preprocessing pipelines
│   ├── lr_borrower.joblib                   # Logistic Regression (Borrower Only)
│   ├── lr_macro.joblib                      # Logistic Regression (Borrower + Macro)
│   ├── rf_borrower.joblib                   # Random Forest (Borrower Only)
│   ├── rf_macro.joblib                      # Random Forest (Borrower + Macro)
│   ├── xgb_borrower.joblib / .json          # XGBoost (Borrower Only)
│   ├── xgb_macro.joblib / .json             # XGBoost (Borrower + Macro)
│   ├── preprocessor_borrower.joblib         # ColumnTransformer for Model A
│   └── preprocessor_macro.joblib            # ColumnTransformer for Model B
│
├── predictions/                             # Model prediction outputs
│   ├── val_predictions.csv                  # Validation probability predictions
│   └── test_predictions.csv                 # Test probability predictions and binary classifications
│
├── reports/
│   ├── figures/                             # 17 Exploratory Data Analysis figures
│   │   └── ...
│   ├── figures/modeling/                    # 8 Publication-quality modeling figures
│   │   ├── 01_roc_curves_comparison.png
│   │   ├── 02_pr_curves_comparison.png
│   │   ├── 03_confusion_matrix_best_model.png
│   │   ├── 04_calibration_curve_best_model.png
│   │   ├── 05_roc_auc_macro_lift_comparison.png
│   │   ├── 06_pr_auc_macro_lift_comparison.png
│   │   ├── 07_default_recall_comparison.png
│   │   └── 08_default_precision_comparison.png
│   │
│   ├── model_results/
│   │   ├── model_metrics.csv                # Complete test metrics across all 6 models
│   │   ├── macro_lift_comparison.csv        # Delta ROC-AUC, PR-AUC, F1, Recall, Precision
│   │   ├── threshold_analysis.csv           # Validation-locked threshold optimization
│   │   ├── feature_importance.csv           # Gini and Gain feature importances
│   │   ├── final_test_results.csv           # Unabridged evaluation data
│   │   └── modeling_report.txt              # Comprehensive execution summary
│   │
│   ├── leakage_audit.csv                    # Classification across 59 features
│   ├── yearly_macro_default_summary.csv     # Annual macro indicator & default rate table
│   ├── feature_dictionary.csv               # Academic feature dictionary & groups
│   └── split_summary.csv                    # Counts and default rates per split
│
├── src/
│   ├── preprocess.py                        # Initial cleaning, filtering, and WDI merge
│   ├── create_modeling_splits.py            # Stratified 500k sampling script
│   ├── eda.py                              # Comprehensive EDA, audit, and figures
│   └── train_and_evaluate.py               # 6-Model training, threshold locking, test evaluation
│
└── README.md                                # Project documentation
```

---

### Experimental Methodology & Modeling Setup

#### 1. Controlled Two-Feature Design
To test whether macroeconomic factors add predictive power beyond borrower-level attributes:
- **Model A (Borrower Only — 22 Features)**:
  `loan_amnt`, `term_months`, `int_rate`, `installment`, `grade`, `sub_grade`, `emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `purpose`, `dti`, `delinq_2yrs`, `fico_range_low`, `fico_range_high`, `inq_last_6mths`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, `pub_rec_bankruptcies`.
  *(92 dimensions after One-Hot Encoding)*.
- **Model B (Borrower + Macro — 27 Features)**:
  All 22 features from Model A plus: `unemployment`, `inflation`, `GDP_growth`, `real_interest_rate`, `GDP_per_capita`.
  *(97 dimensions after One-Hot Encoding)*.
- **Strict Integrity Constraint**: `issue_year` is strictly excluded from feature sets to prevent lookahead target leakage.

#### 2. Chronological Splitting (Recession-Aware)
- **TRAIN (2007–2014)**: 174,961 loans (16.96% default rate). Captures Great Recession (2007-2009) and early recovery.
- **VALIDATION (2015–2016)**: 259,361 loans (21.54% default rate). Used strictly for hyperparameter selection and threshold locking.
- **TEST (2017)**: 65,677 loans (23.13% default rate). This was an out-of-time evaluation cohort, but its results have now been inspected and it must not be described as a fresh untouched holdout for future work.
- *Strict Rule for the recorded run: Zero test data was used during preprocessing, hyperparameter selection, early stopping, or threshold selection. New extensions remain validation-only unless explicitly labeled post-hoc test analyses.*

#### 3. Preprocessing & Class Imbalance Handling
- **Preprocessors**: Imputation (`SimpleImputer(strategy='median')`), scaling (`StandardScaler()`), and encoding (`OneHotEncoder(handle_unknown='ignore')`) were fit strictly on the **Training set** and applied out-of-sample.
- **Class Imbalance**: Natural train imbalance (Non-Default: 145,288 vs Default: 29,673 $\rightarrow$ 4.896:1) handled via:
  - Logistic Regression: `class_weight='balanced'`
  - Random Forest: `class_weight='balanced_subsample'`
  - XGBoost: `scale_pos_weight = 4.8963` (calculated strictly from train target)

---

### Empirical Results on 2017 Out-of-Time Test Set (65,677 Loans)

#### Model Performance (Locked Validation Thresholds)
| Model | Feature Configuration | Locked Threshold | ROC-AUC | PR-AUC | Gini | F1 | Precision | Recall | Specificity | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Borrower Only | 0.51 | **0.7052** | 0.3959 | 0.4104 | 0.4608 | 0.3600 | 0.6400 | 0.6576 | 0.2189 |
| **Logistic Regression** | Borrower + Macro | 0.42 | **0.7053** | 0.3961 | 0.4107 | 0.4384 | 0.4003 | 0.4844 | 0.7816 | 0.1727 |
| **Random Forest** | Borrower Only | 0.49 | 0.6994 | 0.3903 | 0.3987 | 0.4573 | 0.3599 | 0.6268 | 0.6645 | 0.2064 |
| **Random Forest** | Borrower + Macro | 0.47 | 0.6988 | 0.3911 | 0.3976 | 0.4585 | 0.3482 | 0.6714 | 0.6217 | 0.2067 |
| **XGBoost** | Borrower Only | 0.48 | **0.7048** | **0.3969** | **0.4095** | **0.4627** | 0.3541 | **0.6670** | 0.6339 | 0.2108 |
| **XGBoost** | Borrower + Macro | 0.49 | 0.7032 | 0.3955 | 0.4063 | 0.4613 | 0.3539 | 0.6623 | 0.6360 | 0.2145 |

---

### Macroeconomic Predictive Lift Analysis

| Algorithm | ROC-AUC (Borrower) | ROC-AUC (Macro) | $\Delta$ ROC-AUC | PR-AUC (Borrower) | PR-AUC (Macro) | $\Delta$ PR-AUC | $\Delta$ Recall | $\Delta$ Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7052 | 0.7053 | **+0.0001** | 0.3959 | 0.3961 | **+0.0001** | -0.1555 | **+0.0403** |
| **Random Forest** | 0.6994 | 0.6988 | **-0.0005** | 0.3903 | 0.3911 | **+0.0008** | **+0.0446** | -0.0117 |
| **XGBoost** | 0.7048 | 0.7032 | **-0.0016** | 0.3969 | 0.3955 | **-0.0015** | -0.0047 | -0.0003 |

---

### Key Research Findings
1. **Metric-specific leaders**:
   - **Logistic Regression + Macro** has the highest ROC-AUC (0.7053).
   - **XGBoost Borrower Only** has the highest PR-AUC (0.3969) and locked-threshold F1 (0.4627). Because default detection under imbalance is the primary task, PR-AUC is the declared primary ranking metric; there is no model that is best on every metric.
2. **Empirical Effect of Macroeconomic Indicators**:
   - In cross-sectional discrimination within a single out-of-time test year (2017), macroeconomic variables provide **negligible marginal lift** in ranking discrimination ($\Delta \text{ROC-AUC} \in [-0.0016, +0.0001]$, $\Delta \text{PR-AUC} \in [-0.0015, +0.0008]$).
   - National annual indicators are constant for all loans originated within 2017. Their direct main effects therefore cannot rank borrowers inside that cohort. Refitting and model interactions can still alter rankings, so constancy alone does not prove the cause of every performance difference and a single expansion-year cohort does not demonstrate recession generalization.
   - For Logistic Regression, the macro version has a lower descriptive Brier score (0.1727 versus 0.2189) and higher precision at its separately selected threshold. This is not proof of calibration: class-weighted fitting changes the probability scale, no post-hoc calibrator was fitted, and threshold-dependent precision is not a calibration metric.
3. **Preparedness for SHAP Explainability**:
   - All trained models, preprocessor pipelines, and feature names are saved in `models/` ready for TreeSHAP analysis in Stage 3.

### Methodology audit and extensions

- All six primary models were retrained on 2026-10-12 after the audit. Their selected configurations, validation-locked thresholds, and reported metrics reproduce the archived run.
- The final same-year WDI indicators are retrospective annual quantities and were not guaranteed to be available at each loan's origination date. The primary saved macro results must therefore be interpreted as contemporaneous association, not deployable real-time prediction. A validation-only sensitivity analysis in `src/methodology_extensions.py` uses prior-year values and never opens the 2017 file.
- That lagged-macro logistic sensitivity produced a small validation ranking gain (ROC-AUC +0.0020; PR-AUC +0.00044) but worse Brier score (+0.01238) and log loss (+0.02720); it does not justify replacing the main model.
- A compact pre-pruned CART baseline was added for readable global rules. Its best validation PR-AUC (0.3776) was below logistic regression (0.4112), so it is retained only as an interpretability baseline.
- Paired bootstrap intervals on the already-inspected 2017 predictions show that Logistic Regression and Random Forest PR-AUC lifts include zero; XGBoost macro lift is negative for both ROC-AUC and PR-AUC. These intervals are post-hoc uncertainty estimates, not a new holdout evaluation.
- The target includes only `Fully Paid`, `Charged Off`, and `Default`. `Current`, late, and other unresolved states are excluded rather than treated as non-default. Consequently, results are conditional on eventually resolved loans and may contain vintage/maturity selection bias, especially for 60-month loans from recent vintages.
- Logistic coefficients, saved configurations, and classification log loss are exported under `reports/model_results/`. Coefficients are conditional associations; correlated grade/sub-grade and FICO fields, standardized numeric units, one-hot reference structure, and balanced class weights limit causal and probability interpretations.
- The full course-concept decision table and remaining limitations are in `reports/course_concept_audit.md`.
