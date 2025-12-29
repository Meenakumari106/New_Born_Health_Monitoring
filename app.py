import streamlit as st
import joblib
import pandas as pd

# Load models
models = {
    "Random Forest": joblib.load("random_forest .pkl"),
    "Logistic Regression": joblib.load("logistic_regression.pkl"),
    "Gradient Boosting": joblib.load("gradient_boosting.pkl"),
    "Decision Tree": joblib.load("decision_tree.pkl"),
    "SVM": joblib.load("svm.pkl")
}

FEATURES = [
    'gestational_age_weeks', 'birth_weight_kg', 'birth_length_cm',
    'birth_head_circumference_cm', 'age_days', 'weight_kg', 'length_cm',
    'head_circumference_cm', 'temperature_c', 'heart_rate_bpm',
    'respiratory_rate_bpm', 'oxygen_saturation',
    'feeding_frequency_per_day', 'urine_output_count', 'stool_count',
    'jaundice_level_mg_dl', 'apgar_score', 'feeding_type_encoded',
    'gender_encoded', 'immunizations_encoded', 'reflexes_normal_encoded'
]

st.title("Newborn Risk Prediction System")

model_name = st.selectbox("Select Model", list(models.keys()))

input_data = {}

for feature in FEATURES:
    input_data[feature] = st.number_input(feature, value=0.0)

if st.button("Predict"):
    df = pd.DataFrame([input_data])
    probability = models[model_name].predict_proba(df)[0][1]
    prediction = int(probability >= 0.5)

    st.success(f"Prediction: {prediction}")
    st.info(f"Risk Probability: {probability:.2f}")
