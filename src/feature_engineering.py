
# ==========================================
# BANK CHURN - FEATURE ENGINEERING
# File: src/feature_engineering.py
# ==========================================

import pandas as pd


def create_features(df):

    df = df.copy()

    # 1. Balance-to-Salary Ratio
    df["Balance_Salary_Ratio"] = (
        df["Balance"] /
        (df["EstimatedSalary"] + 1)
    )

    # 2. Product Density Indicator
    df["Product_Density"] = (
        df["NumOfProducts"] /
        (df["Tenure"] + 1)
    )

    # 3. Engagement-Product Interaction
    df["Engagement_Product_Interaction"] = (
        df["IsActiveMember"] *
        df["NumOfProducts"]
    )

    # 4. Age-Tenure Interaction
    df["Age_Tenure_Interaction"] = (
        df["Age"] *
        df["Tenure"]
    )

    print("Feature engineering completed!")
    print("New features created: 4")

    return df
