# Bank Customer Churn Prediction & Risk Scoring

## Project Overview

This project uses machine learning to predict customer churn in the banking sector and identify customers who may be at risk of leaving the bank.

The solution includes data analysis, feature engineering, machine learning model evaluation, explainability, customer-level risk scoring, and an interactive Streamlit dashboard.

## Business Problem

Customer churn can negatively impact a bank's revenue and long-term customer relationships. This project aims to help identify potential churn customers so that retention teams can prioritize their engagement.

## Objectives

- Analyze customer churn patterns.
- Clean and preprocess customer data.
- Engineer meaningful predictive features.
- Train and compare multiple machine learning models.
- Explain model predictions using SHAP.
- Generate customer churn probabilities and risk categories.
- Build an interactive dashboard for business users.

## Dataset

The project uses a European bank customer dataset containing 10,000 customer records.

Target variable:
- `Exited = 1`: Customer churned.
- `Exited = 0`: Customer retained.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Plotly
- Streamlit
- Joblib
- Pytest

## Machine Learning Models

The following models were trained and evaluated:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting
4. XGBoost

Evaluation metrics include Accuracy, Precision, Recall, F1 Score, ROC AUC, and PR AUC.

## Feature Engineering

Four additional features were created:

- Balance Salary Ratio
- Product Density
- Engagement Product Interaction
- Age Tenure Interaction

## Explainability

SHAP and permutation feature importance are used to understand which features influence model predictions.

## Risk Categories

- Low Risk: Churn probability below 30%.
- Medium Risk: Churn probability from 30% to below 60%.
- High Risk: Churn probability of 60% or above.

These are initial analytical thresholds and should be validated before operational use.

## Dashboard Features

- Business overview and customer KPIs
- Customer behaviour analysis
- Model performance comparison
- Individual customer risk calculator
- High-risk customer identification
- CSV report downloads

## Project Structure

```text
Bank-Churn-Risk-Scoring/
├── dashboard/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
├── src/
├── tests/
├── requirements.txt
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Bank-Churn-Risk-Scoring
```

### 2. Create and activate environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset and trained model

Place the dataset at:

`data/raw/European_Bank.csv`

Run the project notebooks in sequence to create the processed dataset and trained model. The dashboard expects the processed dataset and `models/best_model.joblib`.

### 5. Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Testing

Run automated tests using:

```bash
python -m pytest tests -v
```

## Disclaimer

This project is an analytical and educational machine learning solution. Predictions are estimates, not guarantees of customer behaviour. Risk thresholds and model performance should be validated before use in real banking decisions.