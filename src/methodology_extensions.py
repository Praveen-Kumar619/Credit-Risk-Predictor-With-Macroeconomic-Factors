"""Validation-only methodological extensions for the credit-risk project.

This module deliberately never loads ``test.csv``. It compares borrower-only
logistic regression with a prediction-time-safe, one-year-lagged macro version
on the same training/validation rows and tuning grid. It also fits a small
pre-pruned CART baseline whose purpose is global rule interpretability.

The original six-model artifacts are left untouched. Extension artifacts are
written under ``models/extensions`` and ``reports/model_results/extensions``.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "model_results" / "extensions"
MODEL_DIR = BASE_DIR / "models" / "extensions"
RANDOM_STATE = 42

BORROWER_FEATURES = [
    "loan_amnt", "term_months", "int_rate", "installment", "grade",
    "sub_grade", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "purpose", "dti", "delinq_2yrs",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc",
    "pub_rec_bankruptcies",
]
MACRO_FEATURES = [
    "unemployment", "inflation", "GDP_growth", "real_interest_rate",
    "GDP_per_capita",
]
LAGGED_MACRO_FEATURES = [f"{column}_lag1" for column in MACRO_FEATURES]
CATEGORICAL_FEATURES = [
    "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "purpose",
]


def add_lagged_macro_features(frame: pd.DataFrame, wdi: pd.DataFrame) -> pd.DataFrame:
    """Attach prior-calendar-year final WDI values using only ``issue_year``.

    The supplied WDI file starts in 2007, so 2007 loans have no 2006 lag and
    remain missing. The training-only median imputer handles those 97 rows;
    this is recorded in the extension report rather than silently backfilled.
    """
    result = frame.copy()
    keyed = wdi.set_index("year")
    prior_year = result["issue_year"].astype(int) - 1
    for source, target in zip(MACRO_FEATURES, LAGGED_MACRO_FEATURES):
        result[target] = prior_year.map(keyed[source])
    return result


def build_preprocessor(
    features: list[str], scale_numeric: bool = True
) -> tuple[ColumnTransformer, list[str], list[str]]:
    categorical = [name for name in features if name in CATEGORICAL_FEATURES]
    numerical = [name for name in features if name not in categorical]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformer = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numerical),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
            ]), categorical),
        ],
        sparse_threshold=1.0,
    )
    return transformer, numerical, categorical


def validation_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "Validation_ROC_AUC": roc_auc_score(y_true, probability),
        "Validation_PR_AUC": average_precision_score(y_true, probability),
        "Validation_Brier": brier_score_loss(y_true, probability),
        "Validation_Log_Loss": log_loss(y_true, probability, labels=[0, 1]),
    }


def tune_logistic_pair(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    configurations = [
        ("Borrower_Only", BORROWER_FEATURES),
        ("Borrower_Plus_Lagged_Macro", BORROWER_FEATURES + LAGGED_MACRO_FEATURES),
    ]
    rows = []
    y_train = train["default"].to_numpy()
    y_validation = validation["default"].to_numpy()

    for name, features in configurations:
        preprocessor, numerical, categorical = build_preprocessor(features)
        x_train = preprocessor.fit_transform(train[features])
        x_validation = preprocessor.transform(validation[features])
        best = None
        for c_value in [0.01, 0.1, 1.0, 10.0]:
            model = LogisticRegression(
                C=c_value,
                l1_ratio=0,
                solver="lbfgs",
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
            model.fit(x_train, y_train)
            probability = model.predict_proba(x_validation)[:, 1]
            metrics = validation_metrics(y_validation, probability)
            selection_score = metrics["Validation_PR_AUC"] + metrics["Validation_ROC_AUC"]
            if best is None or selection_score > best[0]:
                best = (selection_score, c_value, model, probability, metrics)

        _, c_value, model, probability, metrics = best
        row = {
            "Feature_Set": name,
            "Train_Rows": len(train),
            "Validation_Rows": len(validation),
            "Best_C": c_value,
            **metrics,
        }
        rows.append(row)
        joblib.dump(preprocessor, MODEL_DIR / f"lr_{name.lower()}_preprocessor.joblib")
        joblib.dump(model, MODEL_DIR / f"lr_{name.lower()}.joblib")

        onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        feature_names = numerical + onehot.get_feature_names_out(categorical).tolist()
        coefficients = pd.DataFrame({
            "Feature_Set": name,
            "Feature": feature_names,
            "Coefficient": model.coef_[0],
            "Odds_Ratio_Per_Transformed_Unit": np.exp(model.coef_[0]),
            "Absolute_Coefficient": np.abs(model.coef_[0]),
        }).sort_values("Absolute_Coefficient", ascending=False)
        coefficients.to_csv(REPORT_DIR / f"lr_{name.lower()}_coefficients.csv", index=False)

    result = pd.DataFrame(rows)
    borrower = result.iloc[0]
    macro = result.iloc[1]
    result["Delta_ROC_AUC_vs_Borrower"] = result["Validation_ROC_AUC"] - borrower["Validation_ROC_AUC"]
    result["Delta_PR_AUC_vs_Borrower"] = result["Validation_PR_AUC"] - borrower["Validation_PR_AUC"]
    result["Delta_Brier_vs_Borrower"] = result["Validation_Brier"] - borrower["Validation_Brier"]
    result["Delta_Log_Loss_vs_Borrower"] = result["Validation_Log_Loss"] - borrower["Validation_Log_Loss"]
    result.to_csv(REPORT_DIR / "lagged_macro_logistic_validation.csv", index=False)
    return result


def tune_interpretable_cart(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    # Trees do not need scaling; keeping original numeric units makes exported
    # thresholds directly readable (interest rate, income, DTI, FICO, etc.).
    preprocessor, numerical, categorical = build_preprocessor(
        BORROWER_FEATURES, scale_numeric=False
    )
    x_train = preprocessor.fit_transform(train[BORROWER_FEATURES])
    x_validation = preprocessor.transform(validation[BORROWER_FEATURES])
    y_train = train["default"].to_numpy()
    y_validation = validation["default"].to_numpy()
    rows = []
    candidates = []

    # Six deliberately small pre-pruned trees: enough to test the baseline
    # without turning the validation set into a large hyperparameter search.
    for max_depth in [3, 4, 5]:
        for min_samples_leaf in [500, 1500]:
            model = DecisionTreeClassifier(
                criterion="gini",
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
            model.fit(x_train, y_train)
            probability = model.predict_proba(x_validation)[:, 1]
            metrics = validation_metrics(y_validation, probability)
            row = {
                "Max_Depth": max_depth,
                "Min_Samples_Leaf": min_samples_leaf,
                "Node_Count": model.tree_.node_count,
                **metrics,
            }
            rows.append(row)
            candidates.append((metrics["Validation_PR_AUC"] + metrics["Validation_ROC_AUC"], model, probability, row))

    result = pd.DataFrame(rows).sort_values(
        ["Validation_PR_AUC", "Validation_ROC_AUC"], ascending=False
    )
    result.to_csv(REPORT_DIR / "interpretable_cart_validation.csv", index=False)
    _, best_model, best_probability, best_row = max(candidates, key=lambda item: item[0])

    thresholds = np.arange(0.20, 0.81, 0.01)
    threshold_scores = [(threshold, f1_score(y_validation, best_probability >= threshold)) for threshold in thresholds]
    best_threshold, best_f1 = max(threshold_scores, key=lambda item: item[1])
    pd.DataFrame([{
        **best_row,
        "Locked_Validation_Threshold": best_threshold,
        "Validation_F1_at_Locked": best_f1,
    }]).to_csv(REPORT_DIR / "interpretable_cart_selected.csv", index=False)

    onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    feature_names = numerical + onehot.get_feature_names_out(categorical).tolist()
    rules = export_text(best_model, feature_names=feature_names, decimals=3)
    (REPORT_DIR / "interpretable_cart_rules.txt").write_text(rules, encoding="utf-8")
    joblib.dump(preprocessor, MODEL_DIR / "interpretable_cart_preprocessor.joblib")
    joblib.dump(best_model, MODEL_DIR / "interpretable_cart.joblib")
    return result


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    validation = pd.read_csv(DATA_DIR / "validation.csv", low_memory=False)
    wdi = pd.read_csv(DATA_DIR / "wdi_clean.csv")

    assert set(train["issue_year"].unique()) == set(range(2007, 2015))
    assert set(validation["issue_year"].unique()) == {2015, 2016}
    train = add_lagged_macro_features(train, wdi)
    validation = add_lagged_macro_features(validation, wdi)

    missing_lag_rows = int(train[LAGGED_MACRO_FEATURES].isna().all(axis=1).sum())
    lagged_results = tune_logistic_pair(train, validation)
    cart_results = tune_interpretable_cart(train, validation)

    summary = [
        "# Validation-only methodology extensions",
        "",
        "This experiment never loads the 2017 test file. Model and threshold choices are based only on the 2007-2014 training set and 2015-2016 validation set.",
        "",
        "## Lagged macro logistic comparison",
        "",
        lagged_results.round(6).to_markdown(index=False),
        "",
        f"The supplied WDI extract begins in 2007, leaving {missing_lag_rows:,} training rows from 2007 without prior-year values; those values are handled by the training-fitted median imputer.",
        "",
        "## Small pre-pruned CART baseline",
        "",
        cart_results.round(6).to_markdown(index=False),
        "",
        "CART is included only as a compact global-rule baseline. Random Forest and XGBoost already cover tree ensembles; ID3 and C4.5 are not claimed as implemented.",
    ]
    (REPORT_DIR / "validation_extension_report.md").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
