
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bank_churn_engineered.csv"
)


def test_trained_model_exists():
    assert MODEL_PATH.exists(), "Trained model file is missing."


def test_model_can_load():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_probability_output():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Exited"]).head(5)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (5, 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
