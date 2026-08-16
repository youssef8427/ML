import streamlit as st
import pandas as pd
import joblib

# 1. Page Configuration (Must be the first command)
st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦", layout="wide")

# 2. Load Model using Cache (Makes the app load much faster)
@st.cache_resource
def load_model():
    # تأكد إن ده اسم أخر وأحسن موديل XGBoost إنت حفظته
    return joblib.load('xgb_best_model.pkl') 

model = load_model()

# 3. Main Header
st.title("🏦 Bank Customer Churn Dashboard")
st.markdown("Predict the likelihood of a customer leaving the bank using advanced Machine Learning.")
st.markdown("---")

# 4. Sidebar for User Inputs
st.sidebar.header("📋 Customer Information")
st.sidebar.markdown("Adjust the values below:")

credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
age = st.sidebar.slider("Age", 18, 100, 35)
tenure = st.sidebar.slider("Tenure (Years)", 0, 10, 5)
balance = st.sidebar.number_input("Balance ($)", 0.0, 250000.0, 50000.0, step=1000.0)
estimated_salary = st.sidebar.number_input("Estimated Salary ($)", 0.0, 250000.0, 60000.0, step=1000.0)
num_products = st.sidebar.selectbox("Number of Products", [1, 2, 3, 4])

st.sidebar.markdown("---")
st.sidebar.markdown("### Categorical Details")
gender = st.sidebar.radio("Gender", ["Male", "Female"], horizontal=True)
geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"])
has_crcard = st.sidebar.selectbox("Has Credit Card?", ["Yes", "No"])
is_active = st.sidebar.selectbox("Is Active Member?", ["Yes", "No"])

# Predict Button in Sidebar
predict_btn = st.sidebar.button("Predict Status 🚀", type="primary", use_container_width=True)

# 5. Dashboard View (Main Page Metrics)
col1, col2, col3 = st.columns(3)
col1.metric(label="Current Balance", value=f"${balance:,.0f}")
col2.metric(label="Estimated Salary", value=f"${estimated_salary:,.0f}")
col3.metric(label="Products Used", value=num_products)

# 6. Prediction Logic
if predict_btn:
    # Data Preprocessing
    gender_val = 1 if gender == "Male" else 0
    has_crcard_val = 1 if has_crcard == "Yes" else 0
    is_active_val = 1 if is_active == "Yes" else 0
    
    geo_germany = 1 if geography == "Germany" else 0
    geo_spain = 1 if geography == "Spain" else 0

    input_data = pd.DataFrame([[
        credit_score, gender_val, age, tenure, balance, num_products, 
        has_crcard_val, is_active_val, estimated_salary, geo_germany, geo_spain
    ]], columns=[
        'CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
        'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Geography_Germany', 'Geography_Spain'
    ])

    # Model Prediction
    prediction = int(model.predict(input_data)[0])
    
    # ⚠️ هنا تم إضافة float() لحل مشكلة شريط التقدم
    prediction_proba = float(model.predict_proba(input_data)[0][1])

    st.markdown("---")
    st.subheader("🔮 Prediction Results")
    
    result_col1, result_col2 = st.columns([1, 2])
    
    with result_col1:
        if prediction == 1:
            st.error("⚠️ HIGH RISK OF CHURN")
        else:
            st.success("✅ CUSTOMER WILL STAY")
            
    with result_col2:
        st.write("**Churn Probability:**")
        
        # Visual Progress Bar
        st.progress(prediction_proba, text=f"Probability: {prediction_proba:.1%}")
        
        # Display Actionable Insight
        if prediction == 1:
            st.info("💡 Action: Offer a retention discount or have customer support contact them immediately.")
        else:
            st.info("💡 Action: Routine follow-up. Customer relationship is currently stable.")