"""
Synthetic Telecom Customer Churn Dataset Generator

Generates a dataset modeled after the IBM Telco Customer Churn dataset
with 7,043 records and realistic feature distributions.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_telecom_dataset(n_samples: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic telecom churn dataset with realistic distributions."""
    rng = np.random.RandomState(seed)

    # --- Demographics ---
    gender = rng.choice(["Male", "Female"], n_samples)
    senior_citizen = rng.binomial(1, 0.16, n_samples)
    partner = rng.choice(["Yes", "No"], n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_samples, p=[0.30, 0.70])

    # --- Tenure (months) ---
    # Bimodal: many new customers + many long-term customers
    cluster = rng.choice([0, 1], n_samples, p=[0.45, 0.55])
    tenure = np.where(
        cluster == 0,
        rng.exponential(scale=8, size=n_samples).clip(1, 72),
        rng.normal(loc=50, scale=15, size=n_samples).clip(1, 72),
    ).astype(int)

    # --- Services ---
    phone_service = rng.choice(["Yes", "No"], n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], n_samples, p=[0.42, 0.58]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n_samples, p=[0.34, 0.44, 0.22]
    )
    has_internet = internet_service != "No"

    def _internet_addon(p_yes=0.40):
        return np.where(
            ~has_internet,
            "No internet service",
            rng.choice(["Yes", "No"], n_samples, p=[p_yes, 1 - p_yes]),
        )

    online_security = _internet_addon(0.29)
    online_backup = _internet_addon(0.34)
    device_protection = _internet_addon(0.34)
    tech_support = _internet_addon(0.29)
    streaming_tv = _internet_addon(0.38)
    streaming_movies = _internet_addon(0.39)

    # --- Account ---
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        n_samples,
        p=[0.55, 0.21, 0.24],
    )
    paperless_billing = rng.choice(["Yes", "No"], n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # --- Charges ---
    base_charge = np.where(
        internet_service == "Fiber optic",
        rng.normal(80, 15, n_samples),
        np.where(
            internet_service == "DSL",
            rng.normal(55, 12, n_samples),
            rng.normal(25, 8, n_samples),
        ),
    ).clip(18.25, 118.75)

    monthly_charges = np.round(base_charge, 2)
    total_charges = np.round(monthly_charges * tenure * rng.uniform(0.9, 1.1, n_samples), 2)

    # --- Churn (target) ---
    # Churn probability driven by realistic factors
    churn_logit = (
        -1.5
        + 0.8 * (contract == "Month-to-month").astype(float)
        - 0.5 * (contract == "Two year").astype(float)
        + 0.6 * (internet_service == "Fiber optic").astype(float)
        - 0.02 * tenure
        + 0.5 * (payment_method == "Electronic check").astype(float)
        + 0.3 * (online_security == "No").astype(float)
        + 0.3 * (tech_support == "No").astype(float)
        + 0.01 * monthly_charges
        - 0.3 * (partner == "Yes").astype(float)
        + 0.2 * senior_citizen
        + rng.normal(0, 0.3, n_samples)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = (rng.uniform(size=n_samples) < churn_prob).astype(int)

    # Build DataFrame
    df = pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(n_samples)],
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )
    return df


def load_or_generate(data_dir: str = "data", filename: str = "telco_churn.csv") -> pd.DataFrame:
    """Load the dataset from disk or generate it if not present."""
    path = Path(data_dir) / filename
    if path.exists():
        print(f"[DATA] Loading existing dataset from {path}")
        return pd.read_csv(path)

    print(f"[DATA] Generating synthetic telecom dataset ({7043} records)...")
    df = generate_telecom_dataset()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[DATA] Saved to {path}")
    return df


if __name__ == "__main__":
    df = load_or_generate()
    print(f"\nShape: {df.shape}")
    print(f"Churn rate: {df['Churn'].mean():.2%}")
    print(df.head())
