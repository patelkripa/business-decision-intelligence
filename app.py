import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ------------------------------
# Load saved artifacts
# ------------------------------
model = joblib.load("churn_model.pkl")
feature_cols = joblib.load("model_features.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.set_page_config(page_title="Business Decision Intelligence", layout="wide")

st.title("📊 Business Decision Intelligence System")
st.write("Predict customer churn, estimate revenue risk, and recommend actions.")

# ------------------------------
# Upload data
# ------------------------------
st.sidebar.header("Upload Customer Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Data")
    st.dataframe(data.head())

    # ------------------------------
    # Preprocessing
    # ------------------------------
    if "customerID" in data.columns:
        data.drop("customerID", axis=1, inplace=True)

    if "Churn" in data.columns:
        data.drop("Churn", axis=1, inplace=True)

    # Convert TotalCharges if exists
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    # Encode categorical columns
    cat_cols = data.select_dtypes(include="object").columns
    for col in cat_cols:
        data[col] = label_encoder.fit_transform(data[col])

    # Feature Engineering
    if "MonthlyCharges" in data.columns and "tenure" in data.columns:
        data["CLV"] = data["MonthlyCharges"] * data["tenure"]

    if "tenure" in data.columns:
        data["tenure_group"] = pd.cut(
            data["tenure"], bins=[0,12,24,48,60,72], labels=False
        )

    # Align columns with training data
    data = data.reindex(columns=feature_cols, fill_value=0)

    # ------------------------------
    # Prediction
    # ------------------------------
    churn_prob = model.predict_proba(data)[:, 1]
    data["Churn_Probability"] = churn_prob

    # Revenue risk
    if "MonthlyCharges" in data.columns:
        data["Expected_Revenue_Loss"] = data["Churn_Probability"] * data["MonthlyCharges"]
    else:
        data["Expected_Revenue_Loss"] = 0

    # ------------------------------
    # Business Recommendation
    # ------------------------------
    def recommend_action(row):
        if row["Churn_Probability"] > 0.7 and row["Expected_Revenue_Loss"] > 50:
            return "📞 Personal Call + Special Offer"
        elif row["Churn_Probability"] > 0.7:
            return "📧 Discount Email"
        else:
            return "✅ No Action Needed"

    data["Recommended_Action"] = data.apply(recommend_action, axis=1)

    # ------------------------------
    # Output
    # ------------------------------
    st.subheader("📈 Decision Intelligence Output")
    st.dataframe(
        data[["Churn_Probability", "Expected_Revenue_Loss", "Recommended_Action"]]
        .sort_values("Expected_Revenue_Loss", ascending=False)
    )

    # KPIs
    st.subheader("📌 Key Business Metrics")
    col1, col2 = st.columns(2)
    col1.metric("Customers at High Risk", (data["Churn_Probability"] > 0.7).sum())
    col2.metric("Total Revenue at Risk", f"${data['Expected_Revenue_Loss'].sum():.2f}")

else:
    st.info("⬅️ Upload a CSV file to start")
