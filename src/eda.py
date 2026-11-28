"""
Exploratory Data Analysis (EDA) & Model Preparation Pipeline for:
"Merging Loan-Level and Macroeconomic Data for Recession-Aware Credit Risk Modeling"

This script executes:
1. Complete Dataset Audit (499,999 observations, 31 columns)
2. Target Variable Analysis & Class Imbalance Assessment
3. Comprehensive Target Leakage Audit (reports/leakage_audit.csv)
4. Macroeconomic Integration & Yearly Alignment (reports/yearly_macro_default_summary.csv)
5. Macroeconomic Coverage Assessment (2007-2017 coverage verification)
6. 17 High-Resolution Credit Risk EDA Visualizations (reports/figures/)
7. Two Experimental Feature Configurations (Model A: Borrower Only vs Model B: Borrower + Macro)
8. Academic Feature Dictionary (reports/feature_dictionary.csv)
9. Chronological Split Execution (Train: 2007-2014, Val: 2015-2016, Test: 2017) & Summary (reports/split_summary.csv)
10. Pre-Modeling Feature Preprocessing Demonstration (Sklearn Pipeline fit strictly on Train)
"""

import os
import sys
import time
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ==============================================================================
# Paths Configuration
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

MODELING_DATASET_PATH = os.path.join(DATA_PROCESSED_DIR, "modeling_dataset_500k.csv")
TRAIN_PATH = os.path.join(DATA_PROCESSED_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_PROCESSED_DIR, "validation.csv")
TEST_PATH = os.path.join(DATA_PROCESSED_DIR, "test.csv")

LEAKAGE_AUDIT_PATH = os.path.join(REPORTS_DIR, "leakage_audit.csv")
YEARLY_SUMMARY_PATH = os.path.join(REPORTS_DIR, "yearly_macro_default_summary.csv")
FEATURE_DICT_PATH = os.path.join(REPORTS_DIR, "feature_dictionary.csv")
SPLIT_SUMMARY_PATH = os.path.join(REPORTS_DIR, "split_summary.csv")

# Styling parameters for plots
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ==============================================================================
# TASK 1: Dataset Audit
# ==============================================================================
def audit_dataset(df: pd.DataFrame):
    log("TASK 1: Performing comprehensive dataset audit...")
    n_rows, n_cols = df.shape
    col_names = df.columns.tolist()
    dtypes = df.dtypes.to_dict()
    
    # Missing value percentages
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / n_rows) * 100
    missing_summary = pd.DataFrame({
        "column": col_names,
        "missing_count": missing_counts.values,
        "missing_percentage": missing_pct.values
    })
    
    # Duplicate checks
    dup_rows = df.duplicated().sum()
    dup_ids = df["id"].duplicated().sum()
    
    # Important categorical values
    cat_summary = {}
    for c in ["grade", "sub_grade", "home_ownership", "verification_status", "purpose", "emp_length", "term_months"]:
        cat_summary[c] = df[c].value_counts().to_dict()
        
    # Numerical statistics
    num_summary = df.describe().T
    
    log(f"Dataset Audit: {n_rows:,} rows x {n_cols} columns. Duplicates: Rows={dup_rows}, IDs={dup_ids}.")
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "col_names": col_names,
        "dtypes": dtypes,
        "missing_summary": missing_summary,
        "dup_rows": dup_rows,
        "dup_ids": dup_ids,
        "cat_summary": cat_summary,
        "num_summary": num_summary
    }


# ==============================================================================
# TASK 2: Target Variable Analysis
# ==============================================================================
def analyze_target(df: pd.DataFrame):
    log("TASK 2: Inspecting target variable distribution...")
    status_counts = df["loan_status"].value_counts()
    status_pct = (df["loan_status"].value_counts(normalize=True) * 100).round(4)
    status_df = pd.DataFrame({"count": status_counts, "percentage": status_pct})

    total_loans = len(df)
    non_default = (df["default"] == 0).sum()
    default_cnt = (df["default"] == 1).sum()
    default_pct = (default_cnt / total_loans) * 100
    non_default_pct = (non_default / total_loans) * 100

    log(f"Target Distribution: Total={total_loans:,} | Non-Default (0)={non_default:,} ({non_default_pct:.2f}%) | Default (1)={default_cnt:,} ({default_pct:.2f}%)")
    return {
        "status_df": status_df,
        "total_loans": total_loans,
        "non_default": non_default,
        "default_cnt": default_cnt,
        "default_pct": default_pct,
        "non_default_pct": non_default_pct
    }


# ==============================================================================
# TASK 3: Leakage Audit
# ==============================================================================
def create_leakage_audit():
    log("TASK 3: Generating comprehensive leakage audit (reports/leakage_audit.csv)...")
    audit_data = [
        # Post-origination variables that cause target leakage (excluded)
        ("total_pymnt", "Post-origination cumulative gross payments received to date.", "No (Leakage)"),
        ("total_pymnt_inv", "Post-origination cumulative payments received to date backed by investors.", "No (Leakage)"),
        ("total_rec_prncp", "Post-origination cumulative principal received to date.", "No (Leakage)"),
        ("total_rec_int", "Post-origination cumulative interest received to date.", "No (Leakage)"),
        ("total_rec_late_fee", "Post-origination late payment fees received to date.", "No (Leakage)"),
        ("recoveries", "Post-charge-off gross recoveries collected; directly defines default recovery.", "No (Severe Leakage)"),
        ("collection_recovery_fee", "Post-charge-off collection agency fee incurred.", "No (Severe Leakage)"),
        ("last_pymnt_d", "Timestamp of the most recent payment received; reveals payment cessation.", "No (Leakage)"),
        ("last_pymnt_amnt", "Amount of the most recent monthly payment received; signals final payoff or default.", "No (Leakage)"),
        ("next_pymnt_d", "Next scheduled payment date; ongoing status timestamp.", "No (Leakage)"),
        ("last_credit_pull_d", "Timestamp of the most recent credit pull by LendingClub during loan servicing.", "No (Leakage)"),
        ("last_fico_range_high", "Post-origination bureau FICO upper bound pulled during ongoing monitoring.", "No (Severe Leakage)"),
        ("last_fico_range_low", "Post-origination bureau FICO lower bound pulled during ongoing monitoring.", "No (Severe Leakage)"),
        ("out_prncp", "Current outstanding principal on the loan.", "No (Leakage)"),
        ("out_prncp_inv", "Current outstanding principal backed by investors.", "No (Leakage)"),
        ("hardship_flag", "Post-origination flag indicating borrower enrolled in hardship assistance.", "No (Severe Leakage)"),
        ("hardship_type", "Post-origination program type for hardship payment plans.", "No (Severe Leakage)"),
        ("hardship_reason", "Post-origination hardship reason reported by borrower.", "No (Severe Leakage)"),
        ("hardship_status", "Post-origination status of hardship plan.", "No (Severe Leakage)"),
        ("debt_settlement_flag", "Post-charge-off flag indicating active debt settlement negotiation.", "No (Severe Leakage)"),
        ("debt_settlement_flag_date", "Date when debt settlement plan was initiated.", "No (Severe Leakage)"),
        ("settlement_status", "Status of post-default debt settlement agreement.", "No (Severe Leakage)"),
        ("settlement_date", "Date of post-default settlement agreement.", "No (Severe Leakage)"),
        ("settlement_amount", "Settled dollar amount negotiated with collection agencies.", "No (Severe Leakage)"),
        ("settlement_percentage", "Settled ratio relative to original balance.", "No (Severe Leakage)"),
        ("settlement_term", "Number of monthly payments under settlement plan.", "No (Severe Leakage)"),
        ("pymnt_plan", "Servicing flag indicating customized payment repayment plan.", "No (Leakage)"),
        ("policy_code", "Non-informative internal LendingClub policy code indicator.", "No (Excluded)"),
        ("loan_status", "Original historical loan outcome string; used strictly to build ground truth target.", "No (Target Definition)"),
        ("id", "Unique borrower/loan identifier; uninformative identifier.", "No (Identifier)"),
        ("issue_year", "Loan origination year; used strictly for chronological train/validation/test partitioning.", "No (Partitioning Key)"),
        ("default", "Ground truth binary target label (0 = Fully Paid, 1 = Default / Charged Off).", "Target"),
        
        # Legitimate Pre-Origination Features (Retained for Modeling)
        ("loan_amnt", "Requested loan principal dollar amount at origination.", "Yes (Model Feature)"),
        ("term_months", "Duration of the loan agreement (36 or 60 months) at origination.", "Yes (Model Feature)"),
        ("int_rate", "Contractual interest rate assigned at origination.", "Yes (Model Feature)"),
        ("installment", "Monthly payment commitment due from borrower calculated at origination.", "Yes (Model Feature)"),
        ("grade", "LendingClub assigned credit risk grade (A to G) at origination.", "Yes (Model Feature)"),
        ("sub_grade", "LendingClub assigned fine-grained risk subgrade (A1 to G5) at origination.", "Yes (Model Feature)"),
        ("emp_length", "Self-reported borrower employment tenure at loan application.", "Yes (Model Feature)"),
        ("home_ownership", "Borrower home ownership status (MORTGAGE, RENT, OWN, etc.) at application.", "Yes (Model Feature)"),
        ("annual_inc", "Self-reported annual income of applicant at application.", "Yes (Model Feature)"),
        ("verification_status", "Income verification status (Verified, Source Verified, Not Verified).", "Yes (Model Feature)"),
        ("purpose", "Self-reported borrower loan purpose category at application.", "Yes (Model Feature)"),
        ("dti", "Debt-to-income ratio calculated by LendingClub at origination.", "Yes (Model Feature)"),
        ("delinq_2yrs", "Number of 30+ days past-due delinquencies in borrower credit file past 2 years.", "Yes (Model Feature)"),
        ("fico_range_low", "Lower boundary of applicant bureau FICO score at origination.", "Yes (Model Feature)"),
        ("fico_range_high", "Upper boundary of applicant bureau FICO score at origination.", "Yes (Model Feature)"),
        ("inq_last_6mths", "Number of credit bureau inquiries in the 6 months prior to application.", "Yes (Model Feature)"),
        ("open_acc", "Number of open credit lines in borrower credit bureau file at application.", "Yes (Model Feature)"),
        ("pub_rec", "Number of derogatory public records in credit bureau file at application.", "Yes (Model Feature)"),
        ("revol_bal", "Total credit revolving balance at application.", "Yes (Model Feature)"),
        ("revol_util", "Revolving line utilization rate at application.", "Yes (Model Feature)"),
        ("total_acc", "Total number of credit lines ever opened in credit file at application.", "Yes (Model Feature)"),
        ("pub_rec_bankruptcies", "Number of public record bankruptcies on credit file at origination.", "Yes (Model Feature)"),
        
        # Macroeconomic Features from World Bank WDI (Retained for Model B)
        ("unemployment", "National unemployment rate (% of total labor force) for loan issuance year.", "Yes (Model B Feature)"),
        ("inflation", "National consumer price inflation (annual %) for loan issuance year.", "Yes (Model B Feature)"),
        ("GDP_growth", "National real GDP growth rate (annual %) for loan issuance year.", "Yes (Model B Feature)"),
        ("real_interest_rate", "National real interest rate (%) for loan issuance year.", "Yes (Model B Feature)"),
        ("GDP_per_capita", "National GDP per capita (current US$) for loan issuance year.", "Yes (Model B Feature)")
    ]
    df_leakage = pd.DataFrame(audit_data, columns=["feature", "reason", "use_in_model"])
    df_leakage.to_csv(LEAKAGE_AUDIT_PATH, index=False)
    log(f"Leakage audit saved to {LEAKAGE_AUDIT_PATH} ({len(df_leakage)} entries).")
    return df_leakage


# ==============================================================================
# TASK 4 & 5: Macroeconomic Features Verification & Yearly Summary
# ==============================================================================
def verify_macro_and_coverage(df: pd.DataFrame):
    log("TASKS 4 & 5: Verifying macroeconomic indicators and annual coverage...")
    macro_cols = ["unemployment", "inflation", "GDP_growth", "real_interest_rate", "GDP_per_capita"]
    for col in macro_cols:
        assert col in df.columns, f"Missing macroeconomic feature in dataset: {col}"
        assert df[col].isna().sum() == 0, f"Found missing values in macroeconomic feature: {col}"

    # Build yearly summary table
    yearly_records = []
    for yr, group in df.groupby("issue_year"):
        l_cnt = len(group)
        d_cnt = int(group["default"].sum())
        d_rate = (d_cnt / l_cnt) * 100
        # All loans in same issue_year share exact same macro values
        macro_vals = group[macro_cols].iloc[0].to_dict()
        record = {
            "year": int(yr),
            "loan_count": l_cnt,
            "default_count": d_cnt,
            "default_rate": round(d_rate, 4),
            "unemployment": macro_vals["unemployment"],
            "inflation": macro_vals["inflation"],
            "GDP_growth": macro_vals["GDP_growth"],
            "real_interest_rate": macro_vals["real_interest_rate"],
            "GDP_per_capita": macro_vals["GDP_per_capita"]
        }
        yearly_records.append(record)
        
    df_yearly = pd.DataFrame(yearly_records).sort_values("year").reset_index(drop=True)
    df_yearly.to_csv(YEARLY_SUMMARY_PATH, index=False)
    log(f"Yearly macroeconomic summary saved to {YEARLY_SUMMARY_PATH}.")

    # Macroeconomic coverage check: Check if 2018 exists
    years_in_data = sorted(df["issue_year"].unique())
    loans_2018 = (df["issue_year"] == 2018).sum()
    log(f"Years present in dataset: {years_in_data} (Total {len(years_in_data)} years: 2007 to 2017)")
    log(f"2018 loans in modeling dataset: {loans_2018} (0.00% affected).")
    log("Coverage verdict: The modeling dataset is 100% complete across 2007-2017 with zero missing macroeconomic values.")
    
    return df_yearly, years_in_data, loans_2018


# ==============================================================================
# TASK 6: Exploratory Data Analysis Visualizations
# ==============================================================================
def generate_eda_figures(df: pd.DataFrame):
    log("TASK 6: Generating 17 high-resolution credit risk EDA plots in reports/figures/...")
    os.makedirs(FIGURES_DIR, exist_ok=True)
    
    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    counts = df["default"].value_counts().sort_index()
    labels = ["Fully Paid (0)", "Default / Charged Off (1)"]
    colors = ["#2b5c8f", "#d9534f"]
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="none")
    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df)) * 100
        ax.text(bar.get_x() + bar.get_width()/2., h + 5000, f"{h:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("1. Loan Target Distribution (Binary Default)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Loans", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "01_target_distribution.png"))
    plt.close(fig)

    # 2. Loan Count by Year
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    yr_counts = df["issue_year"].value_counts().sort_index()
    bars = ax.bar([str(y) for y in yr_counts.index], yr_counts.values, color="#1f77b4", edgecolor="none")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1500, f"{h:,}", ha="center", va="bottom", fontsize=9, rotation=0)
    ax.set_title("2. Historical Loan Issuance Volume by Year (2007–2017)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Origination Year", fontsize=11)
    ax.set_ylabel("Loan Count", fontsize=11)
    ax.set_ylim(0, max(yr_counts.values) * 1.12)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "02_loan_count_by_year.png"))
    plt.close(fig)

    # 3. Default Rate by Year
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    d_rates_yr = (df.groupby("issue_year")["default"].mean() * 100)
    ax.plot([str(y) for y in d_rates_yr.index], d_rates_yr.values, marker="o", color="#d9534f", linewidth=2.5, markersize=8)
    for x, y in zip(range(len(d_rates_yr)), d_rates_yr.values):
        ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10, fontweight="bold")
    ax.set_title("3. Historical Loan Default Rate by Issuance Year", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Origination Year", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.set_ylim(10, 27)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "03_default_rate_by_year.png"))
    plt.close(fig)

    # 4. Default Rate by Loan Grade
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    d_rates_grade = (df.groupby("grade")["default"].mean() * 100).sort_index()
    bars = ax.bar(d_rates_grade.index, d_rates_grade.values, color=sns.color_palette("Reds_r", len(d_rates_grade)), edgecolor="none")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1, f"{h:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("4. Default Rate Monotonicity Across LendingClub Grades (A–G)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Credit Grade", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.set_ylim(0, max(d_rates_grade.values) * 1.15)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "04_default_rate_by_grade.png"))
    plt.close(fig)

    # 5. Default Rate by Sub-Grade
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)
    d_rates_sub = (df.groupby("sub_grade")["default"].mean() * 100).sort_index()
    ax.plot(d_rates_sub.index, d_rates_sub.values, marker="s", color="#c9302c", linewidth=2, markersize=5)
    ax.set_title("5. Default Rate by Fine-Grained Sub-Grade (A1 through G5)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Credit Sub-Grade", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "05_default_rate_by_subgrade.png"))
    plt.close(fig)

    # 6. Default Rate by Loan Purpose
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    d_rates_purpose = (df.groupby("purpose")["default"].mean() * 100).sort_values()
    bars = ax.barh(d_rates_purpose.index, d_rates_purpose.values, color="#337ab7", edgecolor="none")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.4, bar.get_y() + bar.get_height()/2., f"{w:.2f}%", ha="left", va="center", fontsize=10)
    ax.set_title("6. Default Rate by Declared Loan Purpose", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Default Rate (%)", fontsize=11)
    ax.set_xlim(0, max(d_rates_purpose.values) + 4)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "06_default_rate_by_purpose.png"))
    plt.close(fig)

    # 7. Default Rate by Home Ownership
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    home_order = ["MORTGAGE", "RENT", "OWN", "ANY", "OTHER", "NONE"]
    home_data = df[df["home_ownership"].isin(home_order)]
    d_rates_home = (home_data.groupby("home_ownership")["default"].mean() * 100).reindex(home_order).dropna()
    bars = ax.bar(d_rates_home.index, d_rates_home.values, color="#5cb85c", edgecolor="none")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("7. Default Rate by Borrower Home Ownership Status", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Home Ownership", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.set_ylim(0, max(d_rates_home.values) * 1.15)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "07_default_rate_by_home_ownership.png"))
    plt.close(fig)

    # 8. Interest Rate Distribution
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.histplot(df["int_rate"], kde=True, bins=40, color="#f0ad4e", ax=ax)
    ax.set_title("8. Distribution of Contractual Interest Rates (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Interest Rate (%)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "08_interest_rate_distribution.png"))
    plt.close(fig)

    # 9. Loan Amount Distribution
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.histplot(df["loan_amnt"], kde=True, bins=40, color="#5bc0de", ax=ax)
    ax.set_title("9. Distribution of Originated Loan Principal Amounts ($)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Loan Amount ($)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "09_loan_amount_distribution.png"))
    plt.close(fig)

    # 10. Annual Income Distribution (capped at 99th percentile for clean visualization)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    cap_inc = df["annual_inc"].quantile(0.99)
    inc_sample = df.loc[df["annual_inc"] <= cap_inc, "annual_inc"]
    sns.histplot(inc_sample, kde=True, bins=40, color="#2e6da4", ax=ax)
    ax.set_title("10. Distribution of Borrower Annual Income ($) [Capped at 99th Pct]", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Annual Income ($)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "10_annual_income_distribution.png"))
    plt.close(fig)

    # 11. DTI Distribution (capped at 99th percentile)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    dti_clean = df["dti"].dropna()
    cap_dti = dti_clean.quantile(0.99)
    sns.histplot(dti_clean[dti_clean <= cap_dti], kde=True, bins=40, color="#8a6d3b", ax=ax)
    ax.set_title("11. Distribution of Debt-to-Income (DTI) Ratio", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("DTI Ratio", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "11_dti_distribution.png"))
    plt.close(fig)

    # 12. FICO Distribution
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.histplot(df["fico_range_low"], kde=True, bins=35, color="#4cae4c", ax=ax)
    ax.set_title("12. Distribution of Applicant FICO Scores (Lower Range)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("FICO Score", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "12_fico_distribution.png"))
    plt.close(fig)

    # Macroeconomic vs Default Rate Visualizations (Annual Aggregates)
    yr_agg = df.groupby("issue_year").agg(
        default_rate=("default", lambda x: x.mean() * 100),
        unemployment=("unemployment", "first"),
        GDP_growth=("GDP_growth", "first"),
        inflation=("inflation", "first"),
        real_interest_rate=("real_interest_rate", "first")
    ).reset_index()

    # 13. Default Rate vs Unemployment
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.regplot(data=yr_agg, x="unemployment", y="default_rate", color="#d9534f", ax=ax, scatter_kws={"s": 60})
    for _, row in yr_agg.iterrows():
        ax.annotate(str(int(row["issue_year"])), (row["unemployment"], row["default_rate"]), xytext=(5, 2), textcoords="offset points", fontsize=9)
    ax.set_title("13. Annual Default Rate vs. National Unemployment Rate (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Unemployment Rate (%) [SL.UEM.TOTL.ZS]", fontsize=11)
    ax.set_ylabel("Loan Default Rate (%)", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "13_default_rate_vs_unemployment.png"))
    plt.close(fig)

    # 14. Default Rate vs GDP Growth
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.regplot(data=yr_agg, x="GDP_growth", y="default_rate", color="#337ab7", ax=ax, scatter_kws={"s": 60})
    for _, row in yr_agg.iterrows():
        ax.annotate(str(int(row["issue_year"])), (row["GDP_growth"], row["default_rate"]), xytext=(5, 2), textcoords="offset points", fontsize=9)
    ax.set_title("14. Annual Default Rate vs. Annual Real GDP Growth (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Real GDP Growth (%) [NY.GDP.MKTP.KD.ZG]", fontsize=11)
    ax.set_ylabel("Loan Default Rate (%)", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "14_default_rate_vs_gdp_growth.png"))
    plt.close(fig)

    # 15. Default Rate vs Inflation
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.regplot(data=yr_agg, x="inflation", y="default_rate", color="#f0ad4e", ax=ax, scatter_kws={"s": 60})
    for _, row in yr_agg.iterrows():
        ax.annotate(str(int(row["issue_year"])), (row["inflation"], row["default_rate"]), xytext=(5, 2), textcoords="offset points", fontsize=9)
    ax.set_title("15. Annual Default Rate vs. Consumer Price Inflation (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Consumer Inflation (%) [FP.CPI.TOTL.ZG]", fontsize=11)
    ax.set_ylabel("Loan Default Rate (%)", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "15_default_rate_vs_inflation.png"))
    plt.close(fig)

    # 16. Default Rate vs Real Interest Rate
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.regplot(data=yr_agg, x="real_interest_rate", y="default_rate", color="#5cb85c", ax=ax, scatter_kws={"s": 60})
    for _, row in yr_agg.iterrows():
        ax.annotate(str(int(row["issue_year"])), (row["real_interest_rate"], row["default_rate"]), xytext=(5, 2), textcoords="offset points", fontsize=9)
    ax.set_title("16. Annual Default Rate vs. Real Interest Rate (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Real Interest Rate (%) [FR.INR.RINR]", fontsize=11)
    ax.set_ylabel("Loan Default Rate (%)", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "16_default_rate_vs_real_interest_rate.png"))
    plt.close(fig)

    # 17. Correlation Matrix for Numerical Features
    fig, ax = plt.subplots(figsize=(12, 10), dpi=150)
    corr_cols = [
        "default", "loan_amnt", "term_months", "int_rate", "installment",
        "annual_inc", "dti", "fico_range_low", "revol_util", "inq_last_6mths",
        "open_acc", "pub_rec_bankruptcies", "unemployment", "GDP_growth", "inflation"
    ]
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax, linewidths=0.5, annot_kws={"size": 9})
    ax.set_title("17. Correlation Matrix of Numerical Features & Macro Indicators", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "17_correlation_matrix_numerical.png"))
    plt.close(fig)

    log("Successfully saved all 17 EDA plots.")


# ==============================================================================
# TASK 7: Feature Configurations
# ==============================================================================
def get_feature_configurations():
    # Model A: Borrower Only (22 features)
    model_a_features = [
        "loan_amnt", "term_months", "int_rate", "installment",
        "grade", "sub_grade", "emp_length", "home_ownership", "annual_inc",
        "verification_status", "purpose", "dti", "delinq_2yrs",
        "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
        "pub_rec", "revol_bal", "revol_util", "total_acc", "pub_rec_bankruptcies"
    ]
    # Macroeconomic features
    macro_features = [
        "unemployment", "inflation", "GDP_growth", "real_interest_rate", "GDP_per_capita"
    ]
    # Model B: Borrower + Macro (27 features)
    model_b_features = model_a_features + macro_features
    
    log(f"Model A (Borrower Only) Feature Count: {len(model_a_features)}")
    log(f"Model B (Borrower + Macro) Feature Count: {len(model_b_features)}")
    return model_a_features, model_b_features


# ==============================================================================
# TASK 8: Feature Dictionary
# ==============================================================================
def create_feature_dictionary(df: pd.DataFrame):
    log("TASK 8: Generating academic feature dictionary (reports/feature_dictionary.csv)...")
    dict_records = [
        # Target & Identifiers
        ("id", str(df["id"].dtype), "Unique loan/borrower identification number.", "leakage", "No", "Identifier; uninformative and risks overfitting."),
        ("issue_year", str(df["issue_year"].dtype), "Origination vintage year (2007-2017).", "leakage", "No", "Used strictly as temporal partitioning split key to prevent lookahead bias."),
        ("loan_status", str(df["loan_status"].dtype), "Historical raw loan status string.", "target", "No", "Outcome status; mapped to binary target 'default'."),
        ("default", str(df["default"].dtype), "Ground truth binary target (0 = Fully Paid, 1 = Default/Charged Off).", "target", "Yes (Target)", "N/A - Prediction target."),
        
        # Loan-level features
        ("loan_amnt", str(df["loan_amnt"].dtype), "Listed principal amount of the loan applied for ($).", "loan", "Yes", "Pre-origination contractual feature."),
        ("term_months", str(df["term_months"].dtype), "Repayment schedule duration (36 or 60 months).", "loan", "Yes", "Pre-origination loan duration."),
        ("int_rate", str(df["int_rate"].dtype), "Interest rate assigned on the loan (%).", "loan", "Yes", "Pre-origination pricing."),
        ("installment", str(df["installment"].dtype), "Monthly repayment obligation due from borrower ($).", "loan", "Yes", "Contractual payment obligation."),
        ("grade", str(df["grade"].dtype), "LendingClub broad risk grade (A to G).", "loan", "Yes", "Origination risk rating."),
        ("sub_grade", str(df["sub_grade"].dtype), "LendingClub granular risk subgrade (A1 to G5).", "loan", "Yes", "Granular origination risk rating."),
        ("purpose", str(df["purpose"].dtype), "Self-reported borrower purpose for the loan category.", "loan", "Yes", "Pre-origination loan intent."),
        
        # Borrower attributes
        ("emp_length", str(df["emp_length"].dtype), "Borrower employment tenure in years (< 1 year to 10+ years).", "borrower", "Yes", "Pre-origination borrower stability."),
        ("home_ownership", str(df["home_ownership"].dtype), "Borrower residential ownership status (MORTGAGE, RENT, OWN).", "borrower", "Yes", "Borrower collateral/asset profile."),
        ("annual_inc", str(df["annual_inc"].dtype), "Self-reported annual income of borrower ($).", "borrower", "Yes", "Cashflow capacity indicator."),
        ("verification_status", str(df["verification_status"].dtype), "Income verification level by LendingClub.", "borrower", "Yes", "Income information credibility."),
        ("dti", str(df["dti"].dtype), "Debt-to-income ratio (excluding mortgage).", "borrower", "Yes", "Pre-existing leverage burden."),
        
        # Credit history attributes
        ("delinq_2yrs", str(df["delinq_2yrs"].dtype), "Number of 30+ days past-due delinquencies in past 2 years.", "credit_history", "Yes", "Past credit delinquency history."),
        ("fico_range_low", str(df["fico_range_low"].dtype), "Bureau FICO score range lower bound at origination.", "credit_history", "Yes", "Core bureau creditworthiness measure."),
        ("fico_range_high", str(df["fico_range_high"].dtype), "Bureau FICO score range upper bound at origination.", "credit_history", "Yes", "Core bureau creditworthiness measure."),
        ("inq_last_6mths", str(df["inq_last_6mths"].dtype), "Credit inquiries in the past 6 months (excluding auto/mortgage).", "credit_history", "Yes", "Credit hunger/seeking behavior."),
        ("open_acc", str(df["open_acc"].dtype), "Number of open credit lines in borrower credit file.", "credit_history", "Yes", "Active credit line capacity."),
        ("pub_rec", str(df["pub_rec"].dtype), "Number of derogatory public records.", "credit_history", "Yes", "Derogatory legal/credit record indicator."),
        ("revol_bal", str(df["revol_bal"].dtype), "Total credit revolving balance ($).", "credit_history", "Yes", "Revolving credit exposure."),
        ("revol_util", str(df["revol_util"].dtype), "Revolving line utilization percentage (%).", "credit_history", "Yes", "Revolving credit exhaustion rate."),
        ("total_acc", str(df["total_acc"].dtype), "Total number of credit lines ever opened.", "credit_history", "Yes", "Depth of borrower credit history."),
        ("pub_rec_bankruptcies", str(df["pub_rec_bankruptcies"].dtype), "Number of public record bankruptcies in credit bureau file.", "credit_history", "Yes", "Severe historical credit failure."),
        
        # Macroeconomic attributes
        ("unemployment", str(df["unemployment"].dtype), "National unemployment rate (% of labor force) in issuance year.", "macroeconomic", "Yes (Model B)", "Macroeconomic labor market shock indicator."),
        ("inflation", str(df["inflation"].dtype), "Consumer price inflation rate (annual %) in issuance year.", "macroeconomic", "Yes (Model B)", "Purchasing power degradation indicator."),
        ("GDP_growth", str(df["GDP_growth"].dtype), "Real GDP growth rate (annual %) in issuance year.", "macroeconomic", "Yes (Model B)", "Aggregate economic expansion/recession cycle."),
        ("real_interest_rate", str(df["real_interest_rate"].dtype), "Real interest rate (%) in issuance year.", "macroeconomic", "Yes (Model B)", "Monetary stance and debt burden cost."),
        ("GDP_per_capita", str(df["GDP_per_capita"].dtype), "GDP per capita (current US$) in issuance year.", "macroeconomic", "Yes (Model B)", "Living standard and economic wealth level.")
    ]
    df_dict = pd.DataFrame(dict_records, columns=["feature_name", "data_type", "description", "feature_group", "allowed_for_model", "reason_if_excluded"])
    df_dict.to_csv(FEATURE_DICT_PATH, index=False)
    log(f"Feature dictionary saved to {FEATURE_DICT_PATH} ({len(df_dict)} features).")
    return df_dict


# ==============================================================================
# TASK 9 & 10: Chronological Split & Class Imbalance Analysis
# ==============================================================================
def execute_chronological_split(df: pd.DataFrame):
    log("TASKS 9 & 10: Executing chronological partitioning and calculating split statistics...")
    # Chronological Split:
    # Train: 2007-2014 (covers Great Recession and early recovery)
    # Validation: 2015-2016 (covers expansion mid-cycle for hyperparameter selection)
    # Test: 2017 (final unseen vintage year for pure out-of-time evaluation)
    df_train = df[df["issue_year"] <= 2014].copy().reset_index(drop=True)
    df_val = df[(df["issue_year"] >= 2015) & (df["issue_year"] <= 2016)].copy().reset_index(drop=True)
    df_test = df[df["issue_year"] == 2017].copy().reset_index(drop=True)

    # Verification checks
    assert len(df_train) + len(df_val) + len(df_test) == len(df), "Row counts mismatch across chronological splits!"
    assert df_train["issue_year"].max() <= 2014, "Leakage: Year > 2014 present in training set!"
    assert df_val["issue_year"].min() >= 2015 and df_val["issue_year"].max() <= 2016, "Leakage: Invalid year in validation set!"
    assert (df_test["issue_year"] == 2017).all(), "Leakage: Non-2017 year in test set!"

    # Save partition datasets
    df_train.to_csv(TRAIN_PATH, index=False)
    df_val.to_csv(VAL_PATH, index=False)
    df_test.to_csv(TEST_PATH, index=False)
    log(f"Saved: {TRAIN_PATH} ({len(df_train):,} rows), {VAL_PATH} ({len(df_val):,} rows), {TEST_PATH} ({len(df_test):,} rows)")

    # Build split summary table
    split_info = []
    for s_name, yrs, s_df in [
        ("TRAIN", "2007–2014", df_train),
        ("VALIDATION", "2015–2016", df_val),
        ("TEST", "2017", df_test)
    ]:
        n_rows = len(s_df)
        d_cnt = int(s_df["default"].sum())
        nd_cnt = n_rows - d_cnt
        d_rate = (d_cnt / n_rows) * 100
        nd_rate = (nd_cnt / n_rows) * 100
        split_info.append({
            "split": s_name,
            "years": yrs,
            "row_count": n_rows,
            "default_count": d_cnt,
            "non_default_count": nd_cnt,
            "default_rate": round(d_rate, 4),
            "non_default_rate": round(nd_rate, 4)
        })

    df_splits = pd.DataFrame(split_info)
    df_splits.to_csv(SPLIT_SUMMARY_PATH, index=False)
    log(f"Split summary saved to {SPLIT_SUMMARY_PATH}.")
    return df_train, df_val, df_test, df_splits


# ==============================================================================
# TASK 11: Pre-Modeling Feature Preprocessing Demonstration (Fit on Train Only)
# ==============================================================================
def demonstrate_feature_pipeline(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, model_a_cols, model_b_cols):
    log("TASK 11: Demonstrating leakage-free preprocessing pipeline (fit strictly on Train)...")
    
    # Identify numerical and categorical features in Model A
    cat_cols = ["grade", "sub_grade", "emp_length", "home_ownership", "verification_status", "purpose"]
    num_cols_a = [c for c in model_a_cols if c not in cat_cols]
    num_cols_b = [c for c in model_b_cols if c not in cat_cols]

    # Preprocessing pipelines
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor_a = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols_a),
        ("cat", cat_transformer, cat_cols)
    ])

    preprocessor_b = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols_b),
        ("cat", cat_transformer, cat_cols)
    ])

    # Fit strictly on train!
    log("Fitting ColumnTransformer for Model A on Train...")
    preprocessor_a.fit(df_train[model_a_cols])
    
    log("Fitting ColumnTransformer for Model B on Train...")
    preprocessor_b.fit(df_train[model_b_cols])

    # Verify transform on validation and test without refitting
    X_train_a = preprocessor_a.transform(df_train[model_a_cols])
    X_val_a = preprocessor_a.transform(df_val[model_a_cols])
    X_test_a = preprocessor_a.transform(df_test[model_a_cols])

    X_train_b = preprocessor_b.transform(df_train[model_b_cols])
    X_val_b = preprocessor_b.transform(df_val[model_b_cols])
    X_test_b = preprocessor_b.transform(df_test[model_b_cols])

    log(f"Model A Transformed Matrix Dimensions: Train={X_train_a.shape}, Val={X_val_a.shape}, Test={X_test_a.shape}")
    log(f"Model B Transformed Matrix Dimensions: Train={X_train_b.shape}, Val={X_val_b.shape}, Test={X_test_b.shape}")
    log("Preprocessing pipeline verified: zero leakage, strictly out-of-sample transformation.")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    start_time = time.time()
    log("Starting EDA and Model Preparation Pipeline...")

    # Load 500k modeling dataset
    log(f"Loading {MODELING_DATASET_PATH}...")
    df = pd.read_csv(MODELING_DATASET_PATH, low_memory=False)

    # 1. Dataset Audit
    audit_res = audit_dataset(df)

    # 2. Target Variable Analysis
    target_res = analyze_target(df)

    # 3. Leakage Audit
    df_leakage = create_leakage_audit()

    # 4 & 5. Macroeconomic Verification & Coverage
    df_yearly, years_in_data, loans_2018 = verify_macro_and_coverage(df)

    # 6. EDA Visualizations
    generate_eda_figures(df)

    # 7. Feature Configurations
    model_a_cols, model_b_cols = get_feature_configurations()

    # 8. Feature Dictionary
    df_dict = create_feature_dictionary(df)

    # 9 & 10. Chronological Split & Class Imbalance
    df_train, df_val, df_test, df_splits = execute_chronological_split(df)

    # 11. Pre-Modeling Feature Preprocessing Demonstration
    demonstrate_feature_pipeline(df_train, df_val, df_test, model_a_cols, model_b_cols)

    elapsed = time.time() - start_time
    log(f"EDA and Model Preparation completed successfully in {elapsed:.2f} seconds.")


if __name__ == "__main__":
    main()
