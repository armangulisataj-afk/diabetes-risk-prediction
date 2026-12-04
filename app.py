
import streamlit as st
import pandas as pd
import joblib
import json

# Загружаем модель и категории
model = joblib.load("diabetes_model.pkl")

with open("feature_options.json", "r") as file:
    feature_options = json.load(file)

# Настройки страницы
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("Diabetes Risk Prediction")
st.write(
    "Enter the patient's characteristics "
    "to receive a model prediction."
)

st.subheader("Patient Information")

# Числовые признаки
age = st.number_input("Age", min_value=18, max_value=100, value=45)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=26.0)
waist = st.number_input(
    "Waist circumference",
    min_value=40,
    max_value=200,
    value=85
)

# Категориальные признаки
sex = st.selectbox("Sex", feature_options["Sex"])
education = st.selectbox(
    "Education level", feature_options["Education_level"]
)
marital = st.selectbox(
    "Marital status", feature_options["Marital_status"]
)
labor = st.selectbox(
    "Labor status", feature_options["Labor_status"]
)
smoking = st.selectbox("Smoking", feature_options["Smoking"])
alcohol = st.selectbox(
    "Alcohol drinking", feature_options["Alcohol_drinking"]
)
inactivity = st.selectbox(
    "Physical inactivity", feature_options["Physical_inactivity"]
)
salt = st.selectbox(
    "High salt intake", feature_options["High_salt_intake"]
)

# Создаём таблицу с признаками в том же порядке,
# что и при обучении модели
input_data = pd.DataFrame([{
    "Age": age,
    "Sex": sex,
    "Education_level": education,
    "Marital_status": marital,
    "Labor_status": labor,
    "Smoking": smoking,
    "Alcohol_drinking": alcohol,
    "Physical_inactivity": inactivity,
    "High_salt_intake": salt,
    "BMI": bmi,
    "Waist_circumference": waist
}])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    st.write(f"Model probability for class 1: {probability:.2%}")

    if prediction == 1:
        st.warning("The model predicts diabetes.")
    else:
        st.success("The model predicts no diabetes.")

    st.caption(
        "Educational demonstration only. "
        "This model uses synthetic data and is not a medical diagnostic tool."
    )
