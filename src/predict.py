
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

REQUIRED_INPUT_COLUMNS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]


def load_model(model_path=MODEL_PATH):
    """Load the saved churn prediction pipeline."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    return joblib.load(model_path)


def prepare_customer_data(customer_data):
    """Validate input and create the four engineered features."""

    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError(
            "Input must be a dictionary or pandas DataFrame."
        )

    df = customer_data.copy()

    missing_columns = [
        col for col in REQUIRED_INPUT_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing customer columns: {missing_columns}"
        )

    df = df[REQUIRED_INPUT_COLUMNS].copy()

    numeric_columns = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if df[numeric_columns].isnull().any().any():
        raise ValueError("Numeric customer fields cannot be missing.")

    if df[["Geography", "Gender"]].isnull().any().any():
        raise ValueError("Geography and Gender cannot be missing.")

    if (df["EstimatedSalary"] < 0).any():
        raise ValueError("EstimatedSalary cannot be negative.")

    if (df["Balance"] < 0).any():
        raise ValueError("Balance cannot be negative.")

    if (df["Age"] <= 0).any():
        raise ValueError("Age must be greater than zero.")

    if (df["Tenure"] < 0).any():
        raise ValueError("Tenure cannot be negative.")

    if (df["NumOfProducts"] <= 0).any():
        raise ValueError("NumOfProducts must be greater than zero.")

    if not df["HasCrCard"].isin([0, 1]).all():
        raise ValueError("HasCrCard must be 0 or 1.")

    if not df["IsActiveMember"].isin([0, 1]).all():
        raise ValueError("IsActiveMember must be 0 or 1.")

    # Feature engineering
    df["Balance_Salary_Ratio"] = (
        df["Balance"] / (df["EstimatedSalary"] + 1)
    )

    df["Product_Density"] = (
        df["NumOfProducts"] / (df["Tenure"] + 1)
    )

    df["Engagement_Product_Interaction"] = (
        df["IsActiveMember"] * df["NumOfProducts"]
    )

    df["Age_Tenure_Interaction"] = (
        df["Age"] * df["Tenure"]
    )

    return df


def predict_customer_risk(customer_data, model=None):
    """Return churn probability and risk category."""

    if model is None:
        model = load_model()

    prepared_data = prepare_customer_data(customer_data)

    probabilities = model.predict_proba(prepared_data)[:, 1]

    predictions = (probabilities >= 0.50).astype(int)

    results = prepared_data[REQUIRED_INPUT_COLUMNS].copy()

    results["Churn_Probability"] = probabilities
    results["Churn_Prediction"] = predictions

    results["Risk_Category"] = pd.cut(
        probabilities,
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    ).astype(str)

    return results
