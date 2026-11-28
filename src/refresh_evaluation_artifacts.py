"""Refresh derived evaluation artifacts without fitting or selecting models.

This utility uses already-saved predictions and fitted estimators. It adds
classification log loss, exports logistic coefficients, and records the actual
saved estimator configuration. It does not tune against any split.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "reports" / "model_results"
MODEL_DIR = BASE_DIR / "models"
PREDICTION_DIR = BASE_DIR / "predictions"

MODEL_NAMES = [
    "LR_Borrower", "LR_Macro", "RF_Borrower", "RF_Macro",
    "XGB_Borrower", "XGB_Macro",
]


def add_log_loss_to_results() -> dict[str, float]:
    predictions = pd.read_csv(PREDICTION_DIR / "test_predictions.csv")
    y_true = predictions["actual_default"].to_numpy()
    losses = {
        name: log_loss(y_true, predictions[f"prob_{name}"], labels=[0, 1])
        for name in MODEL_NAMES
    }
    for filename in ["final_test_results.csv", "model_metrics.csv"]:
        path = RESULT_DIR / filename
        frame = pd.read_csv(path)
        frame["Log_Loss"] = frame["Model"].map(losses)
        if filename == "model_metrics.csv":
            frame["Log_Loss"] = frame["Log_Loss"].round(4)
        frame.to_csv(path, index=False)
    return losses


def export_logistic_coefficients() -> None:
    records = []
    for name, stem in [("LR_Borrower", "borrower"), ("LR_Macro", "macro")]:
        model = joblib.load(MODEL_DIR / f"lr_{stem}.joblib")
        preprocessor = joblib.load(MODEL_DIR / f"preprocessor_{stem}.joblib")
        feature_names = preprocessor.get_feature_names_out()
        feature_names = [value.split("__", 1)[-1] for value in feature_names]
        for feature, coefficient in zip(feature_names, model.coef_[0]):
            records.append({
                "Model": name,
                "Feature": feature,
                "Coefficient": coefficient,
                "Odds_Ratio_Per_Transformed_Unit": np.exp(coefficient),
                "Absolute_Coefficient": abs(coefficient),
            })
    pd.DataFrame(records).sort_values(
        ["Model", "Absolute_Coefficient"], ascending=[True, False]
    ).to_csv(RESULT_DIR / "logistic_coefficients.csv", index=False)


def export_saved_configurations() -> None:
    records = []
    for name in MODEL_NAMES:
        model = joblib.load(MODEL_DIR / f"{name.lower()}.joblib")
        params = model.get_params(deep=False)
        selected = {
            key: params.get(key)
            for key in [
                "C", "solver", "penalty", "l1_ratio", "class_weight", "max_iter",
                "n_estimators", "max_depth", "min_samples_leaf",
                "max_features", "learning_rate", "subsample",
                "colsample_bytree", "min_child_weight", "scale_pos_weight",
                "tree_method", "eval_metric", "early_stopping_rounds",
                "random_state",
            ]
            if key in params
        }
        records.append({
            "Model": name,
            "Best_Iteration": getattr(model, "best_iteration", None),
            "Configuration_JSON": json.dumps(selected, sort_keys=True, default=str),
        })
    pd.DataFrame(records).to_csv(RESULT_DIR / "saved_model_configurations.csv", index=False)


def export_paired_macro_lift_intervals(n_bootstrap: int = 300) -> None:
    """Add paired, outcome-stratified uncertainty without tuning on test."""
    predictions = pd.read_csv(PREDICTION_DIR / "test_predictions.csv")
    y = predictions["actual_default"].to_numpy()
    class_indices = [np.flatnonzero(y == value) for value in [0, 1]]
    rng = np.random.default_rng(20261012)
    pairs = [
        ("Logistic Regression", "LR_Borrower", "LR_Macro"),
        ("Random Forest", "RF_Borrower", "RF_Macro"),
        ("XGBoost", "XGB_Borrower", "XGB_Macro"),
    ]
    samples = {name: {"roc": [], "pr": []} for name, _, _ in pairs}

    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        y_sample = y[sampled]
        for name, borrower, macro in pairs:
            borrower_probability = predictions[f"prob_{borrower}"].to_numpy()[sampled]
            macro_probability = predictions[f"prob_{macro}"].to_numpy()[sampled]
            samples[name]["roc"].append(
                roc_auc_score(y_sample, macro_probability)
                - roc_auc_score(y_sample, borrower_probability)
            )
            samples[name]["pr"].append(
                average_precision_score(y_sample, macro_probability)
                - average_precision_score(y_sample, borrower_probability)
            )

    records = []
    for name, borrower, macro in pairs:
        borrower_probability = predictions[f"prob_{borrower}"].to_numpy()
        macro_probability = predictions[f"prob_{macro}"].to_numpy()
        point_estimates = {
            "ROC_AUC": roc_auc_score(y, macro_probability) - roc_auc_score(y, borrower_probability),
            "PR_AUC": average_precision_score(y, macro_probability) - average_precision_score(y, borrower_probability),
        }
        for metric, key in [("ROC_AUC", "roc"), ("PR_AUC", "pr")]:
            lower, upper = np.quantile(samples[name][key], [0.025, 0.975])
            records.append({
                "Algorithm": name,
                "Metric": metric,
                "Macro_Minus_Borrower": point_estimates[metric],
                "Paired_Bootstrap_95CI_Lower": lower,
                "Paired_Bootstrap_95CI_Upper": upper,
                "Bootstrap_Replicates": n_bootstrap,
                "Random_Seed": 20261012,
                "Interpretation": "post-hoc uncertainty on already-inspected 2017 cohort",
            })
    pd.DataFrame(records).to_csv(RESULT_DIR / "macro_lift_paired_bootstrap.csv", index=False)


def main() -> None:
    losses = add_log_loss_to_results()
    export_logistic_coefficients()
    export_saved_configurations()
    export_paired_macro_lift_intervals()
    print(pd.Series(losses, name="Log_Loss").round(6).to_string())


if __name__ == "__main__":
    main()
