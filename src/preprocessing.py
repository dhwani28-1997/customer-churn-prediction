"""
Data Preprocessing & Feature Engineering

- Exploratory Data Analysis (EDA)
- Missing value handling
- Encoding categorical variables
- Feature engineering from tenure, contract type, and service usage
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def run_eda(df: pd.DataFrame, output_dir: str = "outputs") -> None:
    """Run exploratory data analysis and save visualizations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Basic info
    print(f"\nDataset shape: {df.shape}")
    print(f"\nChurn distribution:\n{df['Churn'].value_counts(normalize=True).to_string()}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0].to_string()}")
    if df.isnull().sum().sum() == 0:
        print("  (none)")

    print(f"\nNumeric summary:\n{df.describe().round(2).to_string()}")

    # 1. Churn distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    df["Churn"].value_counts().plot.bar(ax=ax, color=["steelblue", "salmon"])
    ax.set_title("Churn Distribution")
    ax.set_xticklabels(["No (0)", "Yes (1)"], rotation=0)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out / "churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Churn rate by contract type
    fig, ax = plt.subplots(figsize=(7, 4))
    churn_by_contract = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
    churn_by_contract.plot.bar(ax=ax, color="coral")
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Churn Rate")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25)
    fig.tight_layout()
    fig.savefig(out / "churn_by_contract.png", dpi=150)
    plt.close(fig)

    # 3. Tenure distribution by churn
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, group in df.groupby("Churn"):
        group["tenure"].plot.hist(ax=ax, bins=30, alpha=0.6, label=f"Churn={label}")
    ax.set_title("Tenure Distribution by Churn")
    ax.set_xlabel("Tenure (months)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tenure_by_churn.png", dpi=150)
    plt.close(fig)

    # 4. Monthly charges distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, group in df.groupby("Churn"):
        group["MonthlyCharges"].plot.hist(ax=ax, bins=30, alpha=0.6, label=f"Churn={label}")
    ax.set_title("Monthly Charges Distribution by Churn")
    ax.set_xlabel("Monthly Charges ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "monthly_charges_by_churn.png", dpi=150)
    plt.close(fig)

    # 5. Correlation heatmap for numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(out / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"\n[EDA] Plots saved to {out}/")


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean data and handle missing values."""
    df = df.copy()

    # Drop customer ID — not a feature
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # TotalCharges may have whitespace strings from real Telco data
    if df["TotalCharges"].dtype == object:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill missing TotalCharges with median
    if df["TotalCharges"].isnull().any():
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Encode Churn target if it's a string
    if df["Churn"].dtype == object:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from tenure, contract, and service usage."""
    df = df.copy()

    # 1. Tenure groups
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    )

    # 2. Average monthly spend = TotalCharges / tenure
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )

    # 3. Number of services subscribed
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["num_services"] = 0
    for col in service_cols:
        if col in df.columns:
            df["num_services"] += (
                df[col].isin(["Yes", "DSL", "Fiber optic"]).astype(int)
            )

    # 4. Has premium support (security + tech support)
    df["has_premium_support"] = (
        (df["OnlineSecurity"] == "Yes") & (df["TechSupport"] == "Yes")
    ).astype(int)

    # 5. Charges per service
    df["charge_per_service"] = np.where(
        df["num_services"] > 0,
        df["MonthlyCharges"] / df["num_services"],
        df["MonthlyCharges"],
    )

    # 6. Is new customer (tenure <= 6 months)
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    # 7. Contract risk score — month-to-month with high charges
    df["contract_risk"] = (
        (df["Contract"] == "Month-to-month").astype(int)
        * df["MonthlyCharges"]
        / 100.0
    )

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode all remaining categorical columns."""
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    # Ensure all columns are numeric
    df = df.astype(float)
    return df


def full_preprocessing_pipeline(df: pd.DataFrame, run_eda_flag: bool = True) -> pd.DataFrame:
    """Run the full preprocessing pipeline."""
    if run_eda_flag:
        run_eda(df)
    df = preprocess(df)
    df = engineer_features(df)
    df = encode_categoricals(df)
    print(f"\n[PREPROCESSING] Final feature matrix: {df.shape[0]} rows x {df.shape[1] - 1} features")
    return df
