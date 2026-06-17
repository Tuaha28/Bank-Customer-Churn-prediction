import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Set page configuration for a premium corporate look
st.set_page_config(page_title="Bank Customer Attrition Risk Portal", layout="centered")

st.title("🏦 Bank Customer Attrition Risk Portal")
st.markdown("This decision-support system leverages an Optuna-tuned CatBoost model to evaluate real-time customer attrition probabilities and output explicit behavioral risk alerts.")

# 1. Load production artifacts safely
@st.cache_resource
def load_pipeline():
    with open('catboost_production_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('power_transformer.pkl', 'rb') as f:
        transformer = pickle.load(f)
    with open('model_features.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, transformer, features

try:
    model, transformer, model_features = load_pipeline()
except FileNotFoundError:
    st.error("Error: Production artifact files missing. Please run the model export cell in your notebook first.")
    st.stop()

# 2. Design input interface grouped by domain metrics
st.subheader("📊 Customer Demographic Profile")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Customer Age", 18, 100, 38)
    gender = st.selectbox("Gender", ["Male", "Female"])
with col2:
    geography = st.selectbox("Country of Residence", ["France", "Germany", "Spain"])
    credit_score = st.slider("Credit Score", 350, 850, 650)

st.subheader("💼 Financial & Relationship Footprint")
col3, col4 = st.columns(2)
with col3:
    balance = st.number_input("Account Balance ($)", min_value=0.0, value=50000.0, step=1000.0)
    num_products = st.slider("Number of Bank Products Owned", 1, 4, 2)
    tenure = st.slider("Tenure (Years with Bank)", 0, 10, 5)
with col4:
    estimated_salary = st.number_input("Estimated Annual Salary ($)", min_value=0.0, value=75000.0, step=1000.0)
    satisfaction_score = st.slider("Customer Satisfaction Score", 1, 5, 3)
    points_earned = st.number_input("Loyalty Points Earned", min_value=0, value=500, step=10)

col5, col6 = st.columns(2)
with col5:
    has_cr_card = st.checkbox("Holds Credit Card", value=True)
    is_active_member = st.checkbox("Active Account Engagement Profile", value=True)
with col6:
    card_type = st.selectbox("Credit Card Tier", ["DIAMOND", "GOLD", "PLATINUM", "SILVER"])

# 3. Dynamic Feature Engineering on Inference Inputs
# Initialize a baseline dataframe tracking the user inputs
input_data = {
    'CreditScore': credit_score, 'Age': age, 'Tenure': tenure, 'Balance': balance,
    'NumOfProducts': num_products, 'HasCrCard': int(has_cr_card), 'IsActiveMember': int(is_active_member),
    'EstimatedSalary': estimated_salary, 'Satisfaction Score': satisfaction_score, 'Point Earned': points_earned,
    'Geography_Germany': 1 if geography == 'Germany' else 0, 'Geography_Spain': 1 if geography == 'Spain' else 0,
    'Gender_Male': 1 if gender == 'Male' else 0, 'Card Type_GOLD': 1 if card_type == 'GOLD' else 0,
    'Card Type_PLATINUM': 1 if card_type == 'PLATINUM' else 0, 'Card Type_SILVER': 1 if card_type == 'SILVER' else 0
}

df_input = pd.DataFrame([input_data])

# Recreate the 6 custom engineered interactions
df_input['BalanceSalaryRatio'] = df_input['Balance'] / (df_input['EstimatedSalary'] + 1e-5)
df_input['PointsPerProduct'] = df_input['Point Earned'] / df_input['NumOfProducts']
df_input['TenurePerAge'] = df_input['Tenure'] / df_input['Age']

df_input['AgeGroup_Age_MiddleAged'] = 1 if 30 < age <= 45 else 0
df_input['AgeGroup_Age_Mature'] = 1 if 45 < age <= 60 else 0
df_input['AgeGroup_Age_Senior'] = 1 if age > 60 else 0

df_input['IsUnproductiveWealthy'] = 1 if (balance > 72000 and num_products == 1) else 0 # Evaluated against median training defaults
df_input['IsDissatisfiedHighEarner'] = 1 if (estimated_salary > 75000 and satisfaction_score <= 2) else 0

# Ensure strict alignment with the training feature schema layout
df_input = df_input[model_features]

# 4. Sequential Scale Transformation
continuous_features_extended = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
                                'EstimatedSalary', 'Satisfaction Score', 'Point Earned',
                                'BalanceSalaryRatio', 'PointsPerProduct', 'TenurePerAge']

df_input[continuous_features_extended] = transformer.transform(df_input[continuous_features_extended])

# 5. Live Inference Execution
if st.button("Analyze Account Attrition Risk", use_container_width=True):
    # Extract the probability profile for class 1 (Churned)
    churn_probability = model.predict_proba(df_input)[0, 1]
    
    # Apply the mathematically optimized threshold found during validation
    optimal_threshold = 0.4654
    is_churn_predicted = churn_probability >= optimal_threshold
    
    st.markdown("---")
    st.subheader("🎯 Risk Assessment Matrix Output")
    
    col_metric1, col_metric2 = st.columns(2)
    with col_metric1:
        st.metric(label="Calculated Attrition Probability", value=f"{churn_probability:.2%}")
    with col_metric2:
        st.metric(label="Calibrated Action Cutoff", value=f"{optimal_threshold:.4f}")
        
    if is_churn_predicted:
        st.error(f"⚠️ HIGH ATTRITION RISK ALERT: This customer crosses the structural risk limit of {optimal_threshold*100:.2f}%. Immediate retention outreach or financial incentive restructuring is strongly advised.")
    else:
        st.success("✅ STABLE STATUS PROFILE: This customer's engagement and financial markers sit within safe retention boundaries.")
