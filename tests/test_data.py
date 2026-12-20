
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bank_churn_engineered.csv"
)


def test_processed_dataset_exists():
    assert DATA_PATH.exists(), "Processed dataset is missing."


def test_dataset_structure():
    df = pd.read_csv(DATA_PATH)

    assert len(df) > 0
    assert "Exited" in df.columns
    assert "CustomerId" not in df.columns
    assert "Surname" not in df.columns
    assert df["Exited"].isin([0, 1]).all()


def test_engineered_features_exist():
    df = pd.read_csv(DATA_PATH)

    expected_features = [
        "Balance_Salary_Ratio",
        "Product_Density",
        "Engagement_Product_Interaction",
        "Age_Tenure_Interaction"
    ]

    for feature in expected_features:
        assert feature in df.columns, f"{feature} is missing."
