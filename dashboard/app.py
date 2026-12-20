
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_model, predict_customer_risk


DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bank_churn_engineered.csv"
)

EVALUATION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "test_model_evaluation.csv"
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Bank Churn Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

div.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_evaluation():
    if not EVALUATION_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(EVALUATION_PATH)


@st.cache_resource
def get_model():
    return load_model()


try:
    df = load_dataset()
    evaluation_df = load_evaluation()
    model = get_model()

except Exception as error:
    st.error(f"Application loading error: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🏦 Bank Churn Intelligence")

st.sidebar.caption(
    "Predictive Modeling & Risk Scoring Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Business Overview",
        "Customer Analysis",
        "Model Performance",
        "Risk Calculator",
        "High Risk Customers"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning based customer churn prediction."
)


# --------------------------------------------------
# COMMON DATA
# --------------------------------------------------

total_customers = len(df)
churned_customers = int(df["Exited"].sum())
retained_customers = total_customers - churned_customers

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers else 0
)


# --------------------------------------------------
# PAGE 1: BUSINESS OVERVIEW
# --------------------------------------------------

if page == "Business Overview":

    st.title("🏦 Bank Customer Churn Dashboard")

    st.write(
        "Monitor customer retention, churn patterns "
        "and predictive risk indicators."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Retained Customers",
        f"{retained_customers:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Churn Distribution")

        target_data = pd.DataFrame({
            "Customer Status": [
                "Retained",
                "Churned"
            ],
            "Customers": [
                retained_customers,
                churned_customers
            ]
        })

        fig = px.pie(
            target_data,
            names="Customer Status",
            values="Customers",
            hole=0.55,
            title="Retained vs Churned"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Churn by Geography")

        geography_data = (
            df.groupby("Geography")["Exited"]
            .agg(["count", "sum"])
            .reset_index()
        )

        geography_data["Churn Rate"] = (
            geography_data["sum"]
            / geography_data["count"] * 100
        )

        fig = px.bar(
            geography_data,
            x="Geography",
            y="Churn Rate",
            text="Churn Rate",
            title="Geographical Churn Rate",
            labels={
                "Churn Rate": "Churn Rate (%)"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Business Insights")

    st.write(
        f"- Overall customer churn rate is {churn_rate:.2f}%."
    )

    if not geography_data.empty:
        highest_geo = geography_data.loc[
            geography_data["Churn Rate"].idxmax(),
            "Geography"
        ]

        st.write(
            f"- Highest observed churn geography: {highest_geo}."
        )

    st.write(
        "- Use predictive risk scores to prioritize customer retention reviews."
    )


# --------------------------------------------------
# PAGE 2: CUSTOMER ANALYSIS
# --------------------------------------------------

elif page == "Customer Analysis":

    st.title("📊 Customer Behaviour Analysis")

    st.subheader("Churn by Gender")

    gender_data = (
        df.groupby("Gender")["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        gender_data,
        x="Gender",
        y="Churn Rate",
        text="Churn Rate",
        title="Gender-wise Churn Rate"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Churn by Age")

    age_data = df.copy()

    age_data["Age Group"] = pd.cut(
        age_data["Age"],
        bins=[0, 30, 45, 60, 100],
        labels=[
            "Below 30",
            "30-45",
            "46-60",
            "Above 60"
        ]
    )

    age_summary = (
        age_data.groupby(
            "Age Group",
            observed=False
        )["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        age_summary,
        x="Age Group",
        y="Churn Rate",
        text="Churn Rate",
        title="Age Group-wise Churn Rate"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Active vs Inactive Customers")

    activity_data = (
        df.groupby("IsActiveMember")["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    activity_data["Member Status"] = (
        activity_data["IsActiveMember"]
        .map({
            0: "Inactive",
            1: "Active"
        })
    )

    fig = px.bar(
        activity_data,
        x="Member Status",
        y="Churn Rate",
        text="Churn Rate",
        title="Activity-wise Churn Rate"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# --------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    if evaluation_df.empty:

        st.warning(
            "Model evaluation report is not available."
        )

    else:

        st.subheader("Model Comparison")

        st.dataframe(
            evaluation_df,
            use_container_width=True
        )

        metric = st.selectbox(
            "Select Performance Metric",
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC AUC",
                "PR AUC"
            ]
        )

        if metric in evaluation_df.columns:

            fig = px.bar(
                evaluation_df,
                x="Model",
                y=metric,
                color="Model",
                title=f"Model Comparison - {metric}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                f"{metric} is not available in evaluation report."
            )

        st.caption(
            "Metrics are calculated on the held-out test dataset."
        )


# --------------------------------------------------
# PAGE 4: RISK CALCULATOR
# --------------------------------------------------

elif page == "Risk Calculator":

    st.title("🎯 Customer Churn Risk Calculator")

    st.write(
        "Enter customer information to estimate churn probability."
    )

    with st.form("customer_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=650
            )

            geography = st.selectbox(
                "Geography",
                ["France", "Germany", "Spain"]
            )

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=35
            )

            tenure = st.number_input(
                "Tenure",
                min_value=0,
                max_value=10,
                value=5
            )

        with col2:

            balance = st.number_input(
                "Balance",
                min_value=0.0,
                value=50000.0,
                step=1000.0
            )

            products = st.number_input(
                "Number of Products",
                min_value=1,
                max_value=4,
                value=2
            )

            credit_card = st.selectbox(
                "Has Credit Card?",
                ["Yes", "No"]
            )

            active_member = st.selectbox(
                "Is Active Member?",
                ["Yes", "No"]
            )

            salary = st.number_input(
                "Estimated Salary",
                min_value=0.0,
                value=60000.0,
                step=1000.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Risk",
            use_container_width=True
        )

    if submitted:

        customer = {
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": (
                1 if credit_card == "Yes" else 0
            ),
            "IsActiveMember": (
                1 if active_member == "Yes" else 0
            ),
            "EstimatedSalary": salary
        }

        try:

            result = predict_customer_risk(
                customer,
                model=model
            )

            probability = (
                result.iloc[0]["Churn_Probability"] * 100
            )

            category = result.iloc[0]["Risk_Category"]

            prediction = result.iloc[0]["Churn_Prediction"]

            st.divider()

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )

            col2.metric(
                "Risk Category",
                category
            )

            col3.metric(
                "Predicted Status",
                "Churn" if prediction == 1 else "Retained"
            )

            st.progress(
                min(max(float(probability / 100), 0.0), 1.0)
            )

            st.info(
                "This is a model-based risk estimate, "
                "not a guaranteed prediction."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# --------------------------------------------------
# PAGE 5: HIGH RISK CUSTOMERS
# --------------------------------------------------

elif page == "High Risk Customers":

    st.title("⚠️ High Risk Customer Identification")

    st.write(
        "Generate churn risk scores for the complete dataset."
    )

    if st.button(
        "Generate Customer Risk Report",
        use_container_width=True
    ):

        with st.spinner(
            "Calculating customer churn probabilities..."
        ):

            try:

                customer_features = df.drop(
                    columns=["Exited"]
                )

                risk_results = predict_customer_risk(
                    customer_features,
                    model=model
                )

                high_risk = risk_results[
                    risk_results["Risk_Category"] == "High Risk"
                ].copy()

                high_risk = high_risk.sort_values(
                    "Churn_Probability",
                    ascending=False
                )

                st.session_state["risk_results"] = risk_results
                st.session_state["high_risk"] = high_risk

            except Exception as error:

                st.error(
                    f"Risk report generation failed: {error}"
                )

    if "risk_results" in st.session_state:

        risk_results = st.session_state["risk_results"]
        high_risk = st.session_state["high_risk"]

        st.metric(
            "High Risk Customers",
            len(high_risk)
        )

        st.subheader("Risk Distribution")

        risk_distribution = (
            risk_results["Risk_Category"]
            .value_counts()
            .reindex(
                ["Low Risk", "Medium Risk", "High Risk"],
                fill_value=0
            )
            .reset_index()
        )

        risk_distribution.columns = [
            "Risk Category",
            "Customers"
        ]

        fig = px.pie(
            risk_distribution,
            names="Risk Category",
            values="Customers",
            hole=0.5
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("High Risk Customer Records")

        st.dataframe(
            high_risk,
            use_container_width=True
        )

        csv_data = risk_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Complete Risk Report",
            data=csv_data,
            file_name="bank_customer_risk_report.csv",
            mime="text/csv"
        )

        high_csv = high_risk.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download High Risk Customers",
            data=high_csv,
            file_name="high_risk_customers.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Click Generate Customer Risk Report to begin."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Bank Customer Churn Prediction & Risk Scoring | "
    "Machine Learning Project | 2026"
)
