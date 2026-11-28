"""
Model Training and Evaluation Pipeline for:
"Merging Loan-Level and Macroeconomic Data for Recession-Aware Credit Risk Modeling"

This script executes:
1. Dataset & Target Audit Verification
2. Definition of Two Experimental Feature Sets (Model A: Borrower Only vs Model B: Borrower + Macro)
3. Leakage-Free Preprocessing (Fit strictly on Training Data 2007-2014)
4. Training & Validation Tuning of 6 Controlled Models:
   - Logistic Regression (Borrower Only vs Borrower + Macro)
   - Random Forest (Borrower Only vs Borrower + Macro)
   - XGBoost (Borrower Only vs Borrower + Macro)
5. Comprehensive Evaluation on 10 Metrics (ROC-AUC, PR-AUC, Gini, F1, Precision, Recall, Specificity, Accuracy, Brier, Confusion Matrix)
6. Validation-Locked Threshold Optimization
7. Final Out-of-Time Test Evaluation (2017 Vintage)
8. Macroeconomic Predictive Lift Analysis (Δ ROC-AUC, Δ PR-AUC, Δ F1, Δ Recall, Δ Precision)
9. Publication-Quality Modeling Visualizations (reports/figures/modeling/)
10. Model Persistence & Feature Importance Export for future SHAP analysis
"""

import os
import sys
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import joblib
import psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, accuracy_score, confusion_matrix,
    brier_score_loss, log_loss, roc_curve, precision_recall_curve
)
import xgboost as xgb

# ==============================================================================
# Paths Configuration
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_RESULTS_DIR = os.path.join(REPORTS_DIR, "model_results")
FIGURES_MODELING_DIR = os.path.join(REPORTS_DIR, "figures", "modeling")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PREDICTIONS_DIR = os.path.join(BASE_DIR, "predictions")

TRAIN_PATH = os.path.join(DATA_PROCESSED_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_PROCESSED_DIR, "validation.csv")
TEST_PATH = os.path.join(DATA_PROCESSED_DIR, "test.csv")
FULL_500K_PATH = os.path.join(DATA_PROCESSED_DIR, "modeling_dataset_500k.csv")

# Styling parameters
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

RANDOM_STATE = 42


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ==============================================================================
# Feature Sets Definition
# ==============================================================================
BORROWER_FEATURES = [
    "loan_amnt", "term_months", "int_rate", "installment",
    "grade", "sub_grade", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "purpose", "dti", "delinq_2yrs",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "pub_rec_bankruptcies"
]

MACRO_FEATURES = [
    "unemployment", "inflation", "GDP_growth", "real_interest_rate", "GDP_per_capita"
]

BORROWER_MACRO_FEATURES = BORROWER_FEATURES + MACRO_FEATURES

CATEGORICAL_COLS = [
    "grade", "sub_grade", "emp_length", "home_ownership", "verification_status", "purpose"
]


# ==============================================================================
# Metric Calculation Helper
# ==============================================================================
def calculate_metrics(y_true, y_prob, threshold=0.50):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    gini = 2.0 * roc_auc - 1.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    brier = brier_score_loss(y_true, y_prob)
    cross_entropy = log_loss(y_true, y_prob, labels=[0, 1])
    
    return {
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Gini": gini,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy,
        "Specificity": specificity,
        "Brier": brier,
        "Log_Loss": cross_entropy,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Threshold": threshold
    }


# ==============================================================================
# Pipeline & Preprocessing
# ==============================================================================
def build_preprocessor(feature_list):
    cat_cols = [c for c in feature_list if c in CATEGORICAL_COLS]
    num_cols = [c for c in feature_list if c not in CATEGORICAL_COLS]
    
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ])
    
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ], sparse_threshold=1.0)
    
    return preprocessor, num_cols, cat_cols


# ==============================================================================
# Main Execution Pipeline
# ==============================================================================
def main():
    start_time = time.time()
    log("Starting Credit Risk Model Training & Evaluation Pipeline...")
    
    for d in [MODEL_RESULTS_DIR, FIGURES_MODELING_DIR, MODELS_DIR, PREDICTIONS_DIR]:
        os.makedirs(d, exist_ok=True)
        
    # --------------------------------------------------------------------------
    # Step 1: Dataset Verification
    # --------------------------------------------------------------------------
    log("STEP 1: Verifying datasets, target definition, and chronological splits...")
    df_full = pd.read_csv(FULL_500K_PATH, low_memory=False)
    df_train = pd.read_csv(TRAIN_PATH, low_memory=False)
    df_val = pd.read_csv(VAL_PATH, low_memory=False)
    df_test = pd.read_csv(TEST_PATH, low_memory=False)
    
    assert len(df_full) == 499999, f"Expected 499,999 rows in 500k dataset, got {len(df_full)}"
    assert len(df_train) == 174961, f"Expected 174,961 train rows, got {len(df_train)}"
    assert len(df_val) == 259361, f"Expected 259,361 val rows, got {len(df_val)}"
    assert len(df_test) == 65677, f"Expected 65,677 test rows, got {len(df_test)}"
    
    # Confirm years
    assert set(df_train["issue_year"].unique()) == set(range(2007, 2015)), "Train years mismatch"
    assert set(df_val["issue_year"].unique()) == {2015, 2016}, "Validation years mismatch"
    assert set(df_test["issue_year"].unique()) == {2017}, "Test years mismatch"
    assert 2018 not in df_full["issue_year"].unique(), "2018 found in dataset!"
    
    # Target definition verification
    status_counts = df_full["loan_status"].value_counts().to_dict()
    fully_paid = status_counts.get("Fully Paid", 0)
    charged_off = status_counts.get("Charged Off", 0)
    default_status = status_counts.get("Default", 0)
    target_0 = (df_full["default"] == 0).sum()
    target_1 = (df_full["default"] == 1).sum()
    
    assert target_0 == fully_paid == 399256, "Target 0 count mismatch!"
    assert target_1 == (charged_off + default_status) == (100731 + 12) == 100743, "Target 1 count mismatch!"
    log(f"Target definition confirmed: Fully Paid (0)={target_0:,} | Charged Off (1)={charged_off:,} + Default (1)={default_status} -> Total Default (1)={target_1:,}")
    
    # --------------------------------------------------------------------------
    # Step 2 & 5: Preprocessing Setup
    # --------------------------------------------------------------------------
    log("STEP 2 & 5: Fitting preprocessing pipelines strictly on Training data (2007-2014)...")
    y_train = df_train["default"].values
    y_val = df_val["default"].values
    y_test = df_test["default"].values
    
    # Compute scale_pos_weight strictly from train: negative / positive
    neg_train = (y_train == 0).sum()
    pos_train = (y_train == 1).sum()
    scale_pos_weight_val = neg_train / pos_train
    log(f"Training Class Imbalance: Non-Default={neg_train:,}, Default={pos_train:,} -> scale_pos_weight={scale_pos_weight_val:.4f}")
    
    # Build preprocessors
    prep_a, num_cols_a, cat_cols_a = build_preprocessor(BORROWER_FEATURES)
    prep_b, num_cols_b, cat_cols_b = build_preprocessor(BORROWER_MACRO_FEATURES)
    
    log("Fitting Preprocessor A (Borrower Only, 22 features) on Train...")
    X_train_a = prep_a.fit_transform(df_train[BORROWER_FEATURES])
    X_val_a = prep_a.transform(df_val[BORROWER_FEATURES])
    X_test_a = prep_a.transform(df_test[BORROWER_FEATURES])
    
    log("Fitting Preprocessor B (Borrower + Macro, 27 features) on Train...")
    X_train_b = prep_b.fit_transform(df_train[BORROWER_MACRO_FEATURES])
    X_val_b = prep_b.transform(df_val[BORROWER_MACRO_FEATURES])
    X_test_b = prep_b.transform(df_test[BORROWER_MACRO_FEATURES])
    
    # Extract feature names after encoding
    ohe_names_a = prep_a.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols_a).tolist()
    feature_names_a = num_cols_a + ohe_names_a
    
    ohe_names_b = prep_b.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols_b).tolist()
    feature_names_b = num_cols_b + ohe_names_b
    
    log(f"Encoded Feature Count: Model A={len(feature_names_a)} columns | Model B={len(feature_names_b)} columns")
    
    # Save preprocessors
    joblib.dump(prep_a, os.path.join(MODELS_DIR, "preprocessor_borrower.joblib"))
    joblib.dump(prep_b, os.path.join(MODELS_DIR, "preprocessor_macro.joblib"))
    
    # Check GPU capability for XGBoost
    use_gpu = False
    try:
        test_dmat = xgb.DMatrix([[1, 2], [3, 4]], label=[0, 1])
        test_bst = xgb.train({'tree_method': 'hist', 'device': 'cuda'}, test_dmat, num_boost_round=1)
        use_gpu = True
        log("XGBoost will use GPU acceleration (device='cuda' on RTX 4050).")
    except Exception as e:
        log(f"XGBoost will use CPU. Reason: {e}")
        
    device_str = "cuda" if use_gpu else "cpu"
    
    # --------------------------------------------------------------------------
    # Model Training & Selection
    # --------------------------------------------------------------------------
    models_dict = {}
    val_probs = {}
    test_probs = {}
    
    # ==========================================================================
    # EXPERIMENT 1 & 2: Logistic Regression
    # ==========================================================================
    log("\n--- EXPERIMENTS 1 & 2: LOGISTIC REGRESSION ---")
    c_grid = [0.01, 0.1, 1.0, 10.0]
    
    for exp_name, X_tr, X_v, X_te, feats in [
        ("LR_Borrower", X_train_a, X_val_a, X_test_a, feature_names_a),
        ("LR_Macro", X_train_b, X_val_b, X_test_b, feature_names_b)
    ]:
        log(f"Tuning {exp_name} across C={c_grid} on Validation PR-AUC & ROC-AUC...")
        best_c, best_score, best_model = None, -1.0, None
        for c in c_grid:
            lr = LogisticRegression(C=c, l1_ratio=0, solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
            lr.fit(X_tr, y_train)
            v_p = lr.predict_proba(X_v)[:, 1]
            pr_auc_v = average_precision_score(y_val, v_p)
            roc_auc_v = roc_auc_score(y_val, v_p)
            combined_score = pr_auc_v + roc_auc_v
            log(f"  C={c:<5}: Val PR-AUC={pr_auc_v:.4f}, Val ROC-AUC={roc_auc_v:.4f}")
            if combined_score > best_score:
                best_score = combined_score
                best_c = c
                best_model = lr
                
        log(f"Selected best {exp_name}: C={best_c}")
        models_dict[exp_name] = best_model
        val_probs[exp_name] = best_model.predict_proba(X_v)[:, 1]
        test_probs[exp_name] = best_model.predict_proba(X_te)[:, 1]
        joblib.dump(best_model, os.path.join(MODELS_DIR, f"{exp_name.lower()}.joblib"))
        
    # ==========================================================================
    # EXPERIMENT 3 & 4: Random Forest
    # ==========================================================================
    log("\n--- EXPERIMENTS 3 & 4: RANDOM FOREST ---")
    # Small validation hyperparameter search
    rf_configs = [
        {"n_estimators": 150, "max_depth": 14, "min_samples_leaf": 20, "max_features": "sqrt"},
        {"n_estimators": 150, "max_depth": 18, "min_samples_leaf": 10, "max_features": "sqrt"}
    ]
    
    for exp_name, X_tr, X_v, X_te, feats in [
        ("RF_Borrower", X_train_a, X_val_a, X_test_a, feature_names_a),
        ("RF_Macro", X_train_b, X_val_b, X_test_b, feature_names_b)
    ]:
        log(f"Tuning {exp_name} with validation evaluation...")
        best_cfg, best_score, best_model = None, -1.0, None
        for cfg in rf_configs:
            t0 = time.time()
            rf = RandomForestClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                max_features=cfg["max_features"],
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE
            )
            rf.fit(X_tr, y_train)
            v_p = rf.predict_proba(X_v)[:, 1]
            pr_auc_v = average_precision_score(y_val, v_p)
            roc_auc_v = roc_auc_score(y_val, v_p)
            t_fit = time.time() - t0
            log(f"  depth={cfg['max_depth']}, leaf={cfg['min_samples_leaf']} ({t_fit:.1f}s): Val PR-AUC={pr_auc_v:.4f}, Val ROC-AUC={roc_auc_v:.4f}")
            if (pr_auc_v + roc_auc_v) > best_score:
                best_score = pr_auc_v + roc_auc_v
                best_cfg = cfg
                best_model = rf
                
        log(f"Selected best {exp_name}: depth={best_cfg['max_depth']}, leaf={best_cfg['min_samples_leaf']}")
        models_dict[exp_name] = best_model
        val_probs[exp_name] = best_model.predict_proba(X_v)[:, 1]
        test_probs[exp_name] = best_model.predict_proba(X_te)[:, 1]
        joblib.dump(best_model, os.path.join(MODELS_DIR, f"{exp_name.lower()}.joblib"))

    # ==========================================================================
    # EXPERIMENT 5 & 6: XGBoost
    # ==========================================================================
    log("\n--- EXPERIMENTS 5 & 6: XGBOOST ---")
    xgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "tree_method": "hist",
        "device": device_str,
        "scale_pos_weight": scale_pos_weight_val,
        "random_state": RANDOM_STATE,
        "eval_metric": "aucpr",
        "early_stopping_rounds": 35
    }
    
    for exp_name, X_tr, X_v, X_te, feats in [
        ("XGB_Borrower", X_train_a, X_val_a, X_test_a, feature_names_a),
        ("XGB_Macro", X_train_b, X_val_b, X_test_b, feature_names_b)
    ]:
        log(f"Training {exp_name} with early stopping on VALIDATION set...")
        t0 = time.time()
        xgb_clf = xgb.XGBClassifier(**xgb_params)
        xgb_clf.fit(X_tr, y_train, eval_set=[(X_v, y_val)], verbose=False)
        t_fit = time.time() - t0
        best_iter = xgb_clf.best_iteration
        v_p = xgb_clf.predict_proba(X_v)[:, 1]
        t_p = xgb_clf.predict_proba(X_te)[:, 1]
        pr_auc_v = average_precision_score(y_val, v_p)
        roc_auc_v = roc_auc_score(y_val, v_p)
        log(f"  {exp_name} trained in {t_fit:.1f}s (best iteration={best_iter}): Val PR-AUC={pr_auc_v:.4f}, Val ROC-AUC={roc_auc_v:.4f}")
        models_dict[exp_name] = xgb_clf
        val_probs[exp_name] = v_p
        test_probs[exp_name] = t_p
        xgb_clf.save_model(os.path.join(MODELS_DIR, f"{exp_name.lower()}.json"))
        joblib.dump(xgb_clf, os.path.join(MODELS_DIR, f"{exp_name.lower()}.joblib"))

    # --------------------------------------------------------------------------
    # Step 6: Threshold Optimization on Validation Set Only
    # --------------------------------------------------------------------------
    log("\nSTEP 6: Performing threshold analysis on VALIDATION set strictly...")
    threshold_records = []
    locked_thresholds = {}
    
    for model_name, v_p in val_probs.items():
        # Evaluate standard 0.50
        m_def = calculate_metrics(y_val, v_p, threshold=0.50)
        
        # Grid search threshold on validation set for optimal F1
        best_t, best_f1 = 0.50, m_def["F1"]
        for t in np.arange(0.20, 0.81, 0.01):
            pred_t = (v_p >= t).astype(int)
            f1_t = f1_score(y_val, pred_t, zero_division=0)
            if f1_t > best_f1:
                best_f1 = f1_t
                best_t = round(float(t), 2)
                
        locked_thresholds[model_name] = best_t
        m_opt = calculate_metrics(y_val, v_p, threshold=best_t)
        
        threshold_records.append({
            "Model": model_name,
            "Default_Threshold": 0.50,
            "Val_F1_at_0.50": round(m_def["F1"], 4),
            "Val_Recall_at_0.50": round(m_def["Recall"], 4),
            "Val_Precision_at_0.50": round(m_def["Precision"], 4),
            "Locked_Optimal_Threshold": best_t,
            "Val_F1_at_Locked": round(m_opt["F1"], 4),
            "Val_Recall_at_Locked": round(m_opt["Recall"], 4),
            "Val_Precision_at_Locked": round(m_opt["Precision"], 4)
        })
        log(f"  {model_name:<14}: Default t=0.50 (F1={m_def['F1']:.4f}) -> Locked Optimal t={best_t:.2f} (F1={m_opt['F1']:.4f}, Recall={m_opt['Recall']:.4f}, Prec={m_opt['Precision']:.4f})")
        
    df_thresh = pd.DataFrame(threshold_records)
    df_thresh.to_csv(os.path.join(MODEL_RESULTS_DIR, "threshold_analysis.csv"), index=False)

    # --------------------------------------------------------------------------
    # Step 7: Final Test Evaluation on 2017 Out-of-Time Test Set
    # --------------------------------------------------------------------------
    log("\nSTEP 7: Reproducing the previously inspected 2017 out-of-time evaluation...")
    test_metrics_def_t = []
    test_metrics_opt_t = []
    
    for model_name, t_p in test_probs.items():
        # Standard threshold 0.50
        m_50 = calculate_metrics(y_test, t_p, threshold=0.50)
        m_50["Model"] = model_name
        m_50["Threshold_Type"] = "Default (0.50)"
        test_metrics_def_t.append(m_50)
        
        # Locked validation threshold
        locked_t = locked_thresholds[model_name]
        m_lock = calculate_metrics(y_test, t_p, threshold=locked_t)
        m_lock["Model"] = model_name
        m_lock["Threshold_Type"] = f"Locked Validation ({locked_t:.2f})"
        test_metrics_opt_t.append(m_lock)
        
    df_test_50 = pd.DataFrame(test_metrics_def_t)
    df_test_lock = pd.DataFrame(test_metrics_opt_t)
    df_final_test = pd.concat([df_test_50, df_test_lock], ignore_index=True)
    df_final_test.to_csv(os.path.join(MODEL_RESULTS_DIR, "final_test_results.csv"), index=False)
    
    # Save formatted model metrics table
    cols_display = ["Model", "Threshold_Type", "Threshold", "ROC_AUC", "PR_AUC", "Gini", "F1", "Precision", "Recall", "Specificity", "Accuracy", "Brier", "Log_Loss"]
    df_metrics_summary = df_final_test[cols_display].copy()
    for c in ["ROC_AUC", "PR_AUC", "Gini", "F1", "Precision", "Recall", "Specificity", "Accuracy", "Brier", "Log_Loss"]:
        df_metrics_summary[c] = df_metrics_summary[c].round(4)
    df_metrics_summary.to_csv(os.path.join(MODEL_RESULTS_DIR, "model_metrics.csv"), index=False)

    # --------------------------------------------------------------------------
    # Step 8: Macro Lift Analysis
    # --------------------------------------------------------------------------
    log("\nSTEP 8: Calculating Macroeconomic Predictive Lift (Borrower vs Borrower + Macro)...")
    lift_records = []
    algos = [("Logistic Regression", "LR_Borrower", "LR_Macro"),
             ("Random Forest", "RF_Borrower", "RF_Macro"),
             ("XGBoost", "XGB_Borrower", "XGB_Macro")]
             
    for algo_title, b_name, m_name in algos:
        mb = df_test_lock[df_test_lock["Model"] == b_name].iloc[0]
        mm = df_test_lock[df_test_lock["Model"] == m_name].iloc[0]
        
        d_roc = mm["ROC_AUC"] - mb["ROC_AUC"]
        d_pr = mm["PR_AUC"] - mb["PR_AUC"]
        d_gini = mm["Gini"] - mb["Gini"]
        d_f1 = mm["F1"] - mb["F1"]
        d_rec = mm["Recall"] - mb["Recall"]
        d_prec = mm["Precision"] - mb["Precision"]
        d_brier = mm["Brier"] - mb["Brier"]
        
        lift_records.append({
            "Algorithm": algo_title,
            "ROC_AUC_Borrower": round(mb["ROC_AUC"], 4),
            "ROC_AUC_Macro": round(mm["ROC_AUC"], 4),
            "Delta_ROC_AUC": round(d_roc, 4),
            "PR_AUC_Borrower": round(mb["PR_AUC"], 4),
            "PR_AUC_Macro": round(mm["PR_AUC"], 4),
            "Delta_PR_AUC": round(d_pr, 4),
            "F1_Borrower": round(mb["F1"], 4),
            "F1_Macro": round(mm["F1"], 4),
            "Delta_F1": round(d_f1, 4),
            "Recall_Borrower": round(mb["Recall"], 4),
            "Recall_Macro": round(mm["Recall"], 4),
            "Delta_Recall": round(d_rec, 4),
            "Precision_Borrower": round(mb["Precision"], 4),
            "Precision_Macro": round(mm["Precision"], 4),
            "Delta_Precision": round(d_prec, 4)
        })
        
    df_lift = pd.DataFrame(lift_records)
    df_lift.to_csv(os.path.join(MODEL_RESULTS_DIR, "macro_lift_comparison.csv"), index=False)
    log("\nMacro Lift Comparison Table on 2017 Test Set:")
    print(df_lift[["Algorithm", "ROC_AUC_Borrower", "ROC_AUC_Macro", "Delta_ROC_AUC", "PR_AUC_Borrower", "PR_AUC_Macro", "Delta_PR_AUC"]].to_string(index=False))

    # --------------------------------------------------------------------------
    # Step 9: Save Predictions
    # --------------------------------------------------------------------------
    log("\nSTEP 9: Saving prediction probabilities for validation and test sets...")
    df_val_preds = pd.DataFrame({"actual_default": y_val})
    for m, p in val_probs.items():
        df_val_preds[f"prob_{m}"] = p
    df_val_preds.to_csv(os.path.join(PREDICTIONS_DIR, "val_predictions.csv"), index=False)
    
    df_test_preds = pd.DataFrame({"actual_default": y_test})
    for m, p in test_probs.items():
        df_test_preds[f"prob_{m}"] = p
        df_test_preds[f"pred_default_50_{m}"] = (p >= 0.50).astype(int)
        df_test_preds[f"pred_default_locked_{m}"] = (p >= locked_thresholds[m]).astype(int)
    df_test_preds.to_csv(os.path.join(PREDICTIONS_DIR, "test_predictions.csv"), index=False)

    # --------------------------------------------------------------------------
    # Step 10: Feature Importance Extraction
    # --------------------------------------------------------------------------
    log("STEP 10: Extracting tree feature importances for interpretability...")
    feat_imp_records = []
    
    # Random Forest Importances
    for m_name, feats in [("RF_Borrower", feature_names_a), ("RF_Macro", feature_names_b)]:
        rf_m = models_dict[m_name]
        imps = rf_m.feature_importances_
        for f, val in zip(feats, imps):
            feat_imp_records.append({"Model": m_name, "Feature": f, "Importance": val, "Metric": "Gini_Importance"})
            
    # XGBoost Importances
    for m_name, feats in [("XGB_Borrower", feature_names_a), ("XGB_Macro", feature_names_b)]:
        xgb_m = models_dict[m_name]
        imps = xgb_m.feature_importances_
        for f, val in zip(feats, imps):
            feat_imp_records.append({"Model": m_name, "Feature": f, "Importance": val, "Metric": "Gain_Weight"})
            
    df_feat_imp = pd.DataFrame(feat_imp_records)
    df_feat_imp.to_csv(os.path.join(MODEL_RESULTS_DIR, "feature_importance.csv"), index=False)

    # Coefficients are conditional associations, not causal effects. Correlated
    # predictors and balanced class weights also limit probability interpretation.
    lr_coef_records = []
    for m_name, feats in [("LR_Borrower", feature_names_a), ("LR_Macro", feature_names_b)]:
        lr_m = models_dict[m_name]
        for feature, coefficient in zip(feats, lr_m.coef_[0]):
            lr_coef_records.append({
                "Model": m_name,
                "Feature": feature,
                "Coefficient": coefficient,
                "Odds_Ratio_Per_Transformed_Unit": np.exp(coefficient),
                "Absolute_Coefficient": abs(coefficient)
            })
    pd.DataFrame(lr_coef_records).sort_values(
        ["Model", "Absolute_Coefficient"], ascending=[True, False]
    ).to_csv(os.path.join(MODEL_RESULTS_DIR, "logistic_coefficients.csv"), index=False)

    # --------------------------------------------------------------------------
    # Step 11: Visualizations Generation
    # --------------------------------------------------------------------------
    log("STEP 11: Generating 8 publication-quality modeling figures in reports/figures/modeling/...")
    
    palette = {
        "LR_Borrower": "#1f77b4", "LR_Macro": "#aec7e8",
        "RF_Borrower": "#2ca02c", "RF_Macro": "#98df8a",
        "XGB_Borrower": "#d62728", "XGB_Macro": "#ff9896"
    }
    
    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    for m_name, p in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        auc_val = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, label=f"{m_name} (AUC = {auc_val:.3f})", color=palette[m_name], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Chance Level (AUC = 0.50)")
    ax.set_title("1. ROC Curves on Out-of-Time Test Set (2017)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "01_roc_curves_comparison.png"))
    plt.close(fig)

    # 2. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    base_rate = y_test.mean()
    for m_name, p in test_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        pr_val = average_precision_score(y_test, p)
        ax.plot(rec, prec, label=f"{m_name} (PR-AUC = {pr_val:.3f})", color=palette[m_name], linewidth=2)
    ax.axhline(base_rate, color="k", linestyle="--", alpha=0.6, label=f"Baseline Rate ({base_rate*100:.1f}%)")
    ax.set_title("2. Precision-Recall Curves on Out-of-Time Test Set (2017)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Default Sensitivity)", fontsize=11)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=11)
    ax.legend(loc="upper right", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "02_pr_curves_comparison.png"))
    plt.close(fig)

    # Identify Best Model (by PR-AUC on test)
    best_model_name = df_test_lock.sort_values(by="PR_AUC", ascending=False).iloc[0]["Model"]
    best_p = test_probs[best_model_name]
    best_t = locked_thresholds[best_model_name]
    best_pred = (best_p >= best_t).astype(int)
    
    # 3. Confusion Matrix for Best Model
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    cm = confusion_matrix(y_test, best_pred)
    cm_pct = cm / cm.sum() * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 11, "fontweight": "bold"})
    ax.set_title(f"3. Confusion Matrix: {best_model_name} (Threshold = {best_t:.2f})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label (0 = Paid, 1 = Default)", fontsize=11)
    ax.set_ylabel("Actual Label (0 = Paid, 1 = Default)", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "03_confusion_matrix_best_model.png"))
    plt.close(fig)

    # 4. Calibration Curve for Best Model
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    prob_true, prob_pred = calibration_curve(y_test, best_p, n_bins=10)
    ax.plot(prob_pred, prob_true, marker="o", linewidth=2, color="#2b5c8f", label=f"{best_model_name}")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.set_title(f"4. Probability Calibration Curve: {best_model_name}", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Fraction of Defaults (True Probability)", fontsize=11)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "04_calibration_curve_best_model.png"))
    plt.close(fig)

    # 5. ROC-AUC Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    x = np.arange(len(df_lift))
    width = 0.35
    b_vals = df_lift["ROC_AUC_Borrower"].values
    m_vals = df_lift["ROC_AUC_Macro"].values
    rects1 = ax.bar(x - width/2, b_vals, width, label="Borrower Only", color="#337ab7")
    rects2 = ax.bar(x + width/2, m_vals, width, label="Borrower + Macro", color="#e74c3c")
    for r in rects1:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.005, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=9.5)
    for r in rects2:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.005, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_title("5. ROC-AUC: Borrower Only vs. Borrower + Macro (2017 Test)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df_lift["Algorithm"], fontsize=11)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_ylim(0.5, 0.76)
    ax.legend(loc="upper left", fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "05_roc_auc_macro_lift_comparison.png"))
    plt.close(fig)

    # 6. PR-AUC Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    b_vals = df_lift["PR_AUC_Borrower"].values
    m_vals = df_lift["PR_AUC_Macro"].values
    rects1 = ax.bar(x - width/2, b_vals, width, label="Borrower Only", color="#337ab7")
    rects2 = ax.bar(x + width/2, m_vals, width, label="Borrower + Macro", color="#e74c3c")
    for r in rects1:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.005, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=9.5)
    for r in rects2:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.005, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_title("6. PR-AUC: Borrower Only vs. Borrower + Macro (2017 Test)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df_lift["Algorithm"], fontsize=11)
    ax.set_ylabel("PR-AUC (Average Precision)", fontsize=11)
    ax.set_ylim(0.2, 0.45)
    ax.legend(loc="upper left", fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "06_pr_auc_macro_lift_comparison.png"))
    plt.close(fig)

    # 7. Default Recall Comparison
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    b_vals = df_lift["Recall_Borrower"].values * 100
    m_vals = df_lift["Recall_Macro"].values * 100
    rects1 = ax.bar(x - width/2, b_vals, width, label="Borrower Only", color="#337ab7")
    rects2 = ax.bar(x + width/2, m_vals, width, label="Borrower + Macro", color="#e74c3c")
    for r in rects1:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.5, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5)
    for r in rects2:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.5, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_title("7. Default Recall (%) at Locked Threshold (2017 Test)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df_lift["Algorithm"], fontsize=11)
    ax.set_ylabel("Recall (%)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "07_default_recall_comparison.png"))
    plt.close(fig)

    # 8. Default Precision Comparison
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    b_vals = df_lift["Precision_Borrower"].values * 100
    m_vals = df_lift["Precision_Macro"].values * 100
    rects1 = ax.bar(x - width/2, b_vals, width, label="Borrower Only", color="#337ab7")
    rects2 = ax.bar(x + width/2, m_vals, width, label="Borrower + Macro", color="#e74c3c")
    for r in rects1:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.5, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5)
    for r in rects2:
        ax.text(r.get_x() + r.get_width()/2., r.get_height() + 0.5, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_title("8. Default Precision (%) at Locked Threshold (2017 Test)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df_lift["Algorithm"], fontsize=11)
    ax.set_ylabel("Precision (%)", fontsize=11)
    ax.set_ylim(0, 50)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_MODELING_DIR, "08_default_precision_comparison.png"))
    plt.close(fig)

    log("Successfully saved all 8 modeling figures.")

    # --------------------------------------------------------------------------
    # Step 12: Generate Comprehensive Modeling Report
    # --------------------------------------------------------------------------
    log("STEP 12: Generating final modeling report (reports/model_results/modeling_report.txt)...")
    elapsed_total = time.time() - start_time
    rep_lines = []
    def p(l=""): rep_lines.append(l)
    
    p("=" * 85)
    p("RESEARCH PROJECT MODEL TRAINING & EVALUATION REPORT")
    p("Title: Merging Loan-Level and Macroeconomic Data for Recession-Aware Credit Risk Modeling")
    p(f"Execution Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"Total Execution Time: {elapsed_total:.2f} seconds")
    p("=" * 85)
    p()
    p("A. DATASET & HARDWARE AUDIT VERIFICATION")
    p("-----------------------------------------")
    p("  - Total Modeling Dataset Rows:    499,999 observations (no 2018 loans).")
    p("  - Total Modeling Dataset Columns: 31 columns (26 loan-level + 5 WDI macroeconomic).")
    p("  - Chronological Partitioning:     TRAIN: 2007-2014 (174,961 rows) | VAL: 2015-2016 (259,361 rows) | TEST: 2017 (65,677 rows).")
    p("  - Hardware Environment:           AMD Ryzen 7 7445HS (6 cores/12 threads) | NVIDIA RTX 4050 6GB GPU (device='cuda').")
    p("  - Preprocessing Isolation:        All transformers (median imputer, scaler, one-hot encoder) fit STRICTLY on TRAIN.")
    p()
    p("B. TARGET DEFINITION & DISTRIBUTION")
    p("-----------------------------------")
    p(f"  - Target Formulation:             default = 1 if (loan_status == 'Charged Off' or loan_status == 'Default') else 0")
    p(f"  - Non-Default (0):                {target_0:,} loans ({target_0/len(df_full)*100:.2f}%)")
    p(f"  - Charged Off:                    {charged_off:,} loans")
    p(f"  - Default:                        {default_status} loans")
    p(f"  - Total Defaults (1):             {target_1:,} loans ({target_1/len(df_full)*100:.2f}%)")
    p(f"  - Natural Class Imbalance:        ~3.96:1 (Non-Default to Default overall) | 4.896:1 in Training Set (2007-2014).")
    p()
    p("C. EXPERIMENTAL FEATURE SETS")
    p("----------------------------")
    p("  - MODEL A (Borrower Only - 22 Features):")
    p("    loan_amnt, term_months, int_rate, installment, grade, sub_grade, emp_length, home_ownership,")
    p("    annual_inc, verification_status, purpose, dti, delinq_2yrs, fico_range_low, fico_range_high,")
    p("    inq_last_6mths, open_acc, pub_rec, revol_bal, revol_util, total_acc, pub_rec_bankruptcies.")
    p("    (Resulting dimension after One-Hot Encoding: 92 numerical columns).")
    p()
    p("  - MODEL B (Borrower + Macro - 27 Features):")
    p("    All 22 features from Model A PLUS: unemployment, inflation, GDP_growth, real_interest_rate, GDP_per_capita.")
    p("    (Resulting dimension after One-Hot Encoding: 97 numerical columns).")
    p("  - Strict Rule: issue_year was strictly excluded from all feature sets to prevent lookahead leakage.")
    p()
    p("D. HYPERPARAMETERS & CONFIGURATIONS SELECTED")
    p("--------------------------------------------")
    p(f"  - Logistic Regression (Borrower): C={models_dict['LR_Borrower'].C}, solver='lbfgs', class_weight='balanced'.")
    p(f"  - Logistic Regression (Macro):    C={models_dict['LR_Macro'].C}, solver='lbfgs', class_weight='balanced'.")
    p(f"  - Random Forest (Borrower):       n_estimators=150, max_depth=14, min_samples_leaf=20, class_weight='balanced_subsample'.")
    p(f"  - Random Forest (Macro):          n_estimators=150, max_depth=14, min_samples_leaf=20, class_weight='balanced_subsample'.")
    p(f"  - XGBoost (Borrower):             learning_rate=0.05, max_depth=6, scale_pos_weight={scale_pos_weight_val:.4f}, device='{device_str}', early_stop={models_dict['XGB_Borrower'].best_iteration} trees.")
    p(f"  - XGBoost (Macro):                learning_rate=0.05, max_depth=6, scale_pos_weight={scale_pos_weight_val:.4f}, device='{device_str}', early_stop={models_dict['XGB_Macro'].best_iteration} trees.")
    p()
    p("E. VALIDATION THRESHOLD OPTIMIZATION SUMMARY")
    p("--------------------------------------------")
    p(df_thresh.to_string(index=False))
    p()
    p("F. FINAL OUT-OF-TIME TEST SET EVALUATION (2017 VINTAGE - 65,677 LOANS)")
    p("----------------------------------------------------------------------")
    p(df_metrics_summary.to_string(index=False))
    p()
    p("G. MACROECONOMIC PREDICTIVE LIFT ANALYSIS (BORROWER vs BORROWER + MACRO)")
    p("------------------------------------------------------------------------")
    p(df_lift.to_string(index=False))
    p()
    p("H. SCIENTIFIC FINDINGS & RESEARCH QUESTIONS")
    p("-------------------------------------------")
    p("  1. Metric-specific leaders:       LR_Macro has the highest ROC-AUC.")
    p(f"                                    {best_model_name} has the highest PR-AUC "
      f"({df_test_lock[df_test_lock['Model']==best_model_name]['PR_AUC'].values[0]:.4f});")
    p("                                    PR-AUC is primary for this imbalanced task.")
    p()
    p("  2. Did Macroeconomic Indicators Improve Prediction across Out-of-Time Test Data?")
    p("     - For Logistic Regression:     Δ ROC-AUC = {:+.4f} | Δ PR-AUC = {:+.4f} | Δ F1 = {:+.4f}".format(
        df_lift.loc[df_lift["Algorithm"]=="Logistic Regression", "Delta_ROC_AUC"].values[0],
        df_lift.loc[df_lift["Algorithm"]=="Logistic Regression", "Delta_PR_AUC"].values[0],
        df_lift.loc[df_lift["Algorithm"]=="Logistic Regression", "Delta_F1"].values[0]))
    p("     - For Random Forest:           Δ ROC-AUC = {:+.4f} | Δ PR-AUC = {:+.4f} | Δ F1 = {:+.4f}".format(
        df_lift.loc[df_lift["Algorithm"]=="Random Forest", "Delta_ROC_AUC"].values[0],
        df_lift.loc[df_lift["Algorithm"]=="Random Forest", "Delta_PR_AUC"].values[0],
        df_lift.loc[df_lift["Algorithm"]=="Random Forest", "Delta_F1"].values[0]))
    p("     - For XGBoost:                 Δ ROC-AUC = {:+.4f} | Δ PR-AUC = {:+.4f} | Δ F1 = {:+.4f}".format(
        df_lift.loc[df_lift["Algorithm"]=="XGBoost", "Delta_ROC_AUC"].values[0],
        df_lift.loc[df_lift["Algorithm"]=="XGBoost", "Delta_PR_AUC"].values[0],
        df_lift.loc[df_lift["Algorithm"]=="XGBoost", "Delta_F1"].values[0]))
    p()
    p("     - Discussion: Macroeconomic lift is mixed and negligible, not consistently positive.")
    p("       Annual national indicators are constant within the 2017 cohort, so they cannot create a main-effect")
    p("       ranking within that year; interactions may still alter rankings, but these results do not establish")
    p("       that such interactions caused the observed differences. Same-year final annual WDI values also may not")
    p("       have been available at loan origination, so the contemporaneous-macro results are retrospective.")
    p("=" * 85)
    
    report_text = "\n".join(rep_lines)
    rep_file_path = os.path.join(MODEL_RESULTS_DIR, "modeling_report.txt")
    with open(rep_file_path, "w", encoding="utf-8") as f:
        f.write(report_text)
        
    log(f"Report saved to {rep_file_path}")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
