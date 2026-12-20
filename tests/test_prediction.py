
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_model, predict_customer_risk


def test_single_customer_prediction():

    customer = {
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Male",
        "Age": 35,
        "Tenure": 5,
        "Balance": 50000,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 60000
    }

    model = load_model()

    result = predict_customer_risk(
        customer,
        model=model
    )

    assert len(result) == 1
    assert "Churn_Probability" in result.columns
    assert "Churn_Prediction" in result.columns
    assert "Risk_Category" in result.columns

    probability = result.iloc[0]["Churn_Probability"]

    assert 0 <= probability <= 1

    assert result.iloc[0]["Risk_Category"] in [
        "Low Risk",
        "Medium Risk",
        "High Risk"
    ]


def test_invalid_customer_input():

    customer = {
        "CreditScore": 650,
        "Geography": "France"
    }

    try:
        predict_customer_risk(customer)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Missing customer fields should raise ValueError."
        )
