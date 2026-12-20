
# ==========================================
# BANK CHURN - DATA CLEANING MODULE
# File: src/data_cleaning.py
# ==========================================

import pandas as pd
from pathlib import Path


REQUIRED_COLUMNS = [
    "Year",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited"
]


def load_data(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print("Dataset Shape:", df.shape)

    return df


def validate_data(df):

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if not set(df["Exited"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Exited must contain only 0 and 1.")

    print("Data validation passed!")

    return True


def clean_data(df):

    df = df.copy()

    validate_data(df)

    # Remove exact duplicate records
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates().copy()

    # Remove non-informative identifier columns
    columns_to_drop = [
        "CustomerId",
        "Surname"
    ]

    # Year is constant in this dataset
    if df["Year"].nunique(dropna=True) <= 1:
        columns_to_drop.append("Year")

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    print("Data cleaning completed!")
    print("Duplicates removed:", duplicate_count)
    print("Removed columns:", columns_to_drop)
    print("Cleaned Dataset Shape:", df.shape)

    return df


def save_clean_data(df, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print("Cleaned dataset saved successfully!")
    print("Saved at:", output_path)
