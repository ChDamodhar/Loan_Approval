import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Config ---
st.set_page_config(
    page_title="Smart Loan Approval", 
    page_icon="💰", 
    layout="wide"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        background-color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Load Assets ---
@st.cache_resource
def load_assets():
    # Adding error handling for missing files
    try:
        models = joblib.load('models/svm_models.pkl')
        scaler = joblib.load('models/scaler.pkl')
        features = joblib.load('models/features.pkl')
        return models, scaler, features
    except FileNotFoundError:
        st.error("Model files not found. Please run your training script first!")
        return None, None, None

models, scaler, features = load_assets()

# --- 1️⃣ Header Section ---
with st.container():
    col1, col2 = st.columns([1, 4])
    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/2830/2830284.png", width=100)
    with col2:
        st.title("Smart Loan Approval System")
        st.markdown("##### *Predicting financial futures with Support Vector Machines*")

st.divider()

# --- 2️⃣ Input Section (Main Panel) ---
st.subheader("📋 Applicant Profile")
c1, c2, c3 = st.columns(3)

with c1:
    income = st.number_input("Applicant Monthly Income ($)", 0, 100000, 5000)
    edu = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
    prop = st.selectbox("Property Location", ["Urban", "Semiurban", "Rural"])

with c2:
    co_income = st.number_input("Co-applicant Income ($)", 0, 50000, 0)
    mar = st.selectbox("Marital Status", ["Married", "Single"], key="mar_status")
    emp = st.selectbox("Self Employed", ["Yes", "No"])

with c3:
    loan_amt = st.number_input("Loan Amount Requested ($)", 0, 1000, 150)
    credit = st.selectbox("Credit History Score", ["Excellent/Good", "Poor/No History"])
    # Map marital status back to binary for internal logic
    mar_mapped = "Yes" if mar == "Married" else "No"

# --- 3️⃣ Model Selection ---
st.markdown("### ⚙️ Engine Settings")
selected_kernel = st.select_slider(
    "Select SVM Kernel Type (Higher complexity from left to right)",
    options=["linear", "poly", "rbf"]
)

st.write("") # Spacer

# --- 4️⃣ Prediction Logic ---
if st.button("Analyze Loan Eligibility"):
    if models is None:
        st.stop()
        
    # Build input dataframe
    input_data = pd.DataFrame(0, index=[0], columns=features)
    
    # Fill values
    input_data['ApplicantIncome'] = income
    input_data['CoapplicantIncome'] = co_income
    input_data['LoanAmount'] = loan_amt
    input_data['Credit_History'] = 1 if credit == "Excellent/Good" else 0
    
    # Mapping dummies
    if mar_mapped == "Yes": input_data['Married_Yes'] = 1
    if edu == "Not Graduate": input_data['Education_Not Graduate'] = 1
    if emp == "Yes": input_data['Self_Employed_Yes'] = 1
    if prop == "Semiurban": input_data['Property_Area_Semiurban'] = 1
    elif prop == "Urban": input_data['Property_Area_Urban'] = 1

    # Scale and Predict
    scaled_input = scaler.transform(input_data)
    model = models[selected_kernel]
    prediction = model.predict(scaled_input)[0]
    prob = model.predict_proba(scaled_input)[0]
    confidence = max(prob) * 100

    # --- 5️⃣ Output Section ---
    st.divider()
    
    res_col1, res_col2 = st.columns([2, 1])
    
    with res_col1:
        if prediction == 1:
            st.success(f"### Result: ✅ LOAN APPROVED")
            st.balloons()
        else:
            st.error(f"### Result: ❌ LOAN REJECTED")
            
        st.info(f"**Analysis:** Using the **{selected_kernel.upper()}** kernel, the system determined this decision based on the applicant's credit reliability and income-to-debt ratio.")

    with res_col2:
        st.metric("Model Confidence", f"{confidence:.1f}%")
        st.progress(confidence / 100)
        
    # --- 6️⃣ Business Explanation ---
    with st.expander("Detailed Business Logic"):
        st.write("#### Why this decision?")
        if credit == "Excellent/Good":
            st.write("🟢 **Strong Credit History:** This is the highest weighted factor in the model.")
        else:
            st.write("🔴 **Risk Warning:** Poor credit history significantly increases the probability of default.")
            
        if income > (loan_amt * 8):
            st.write("🟢 **Income Stability:** The applicant's income is well above the requested loan multiplier.")
        else:
            st.write("🟡 **Income Marginality:** The loan amount is high relative to the stated income.")

st.caption(f"© 2026 Smart Loan Systems | Built with SVM {selected_kernel.capitalize()} Kernel")