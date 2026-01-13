import streamlit as st
import pandas as pd
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Student Performance Predictor", layout="centered")

st.title("🎓 Student Performance Prediction")
st.write("Predict a student's final grade (G3) using academic inputs.")

st.divider()

studytime = st.slider("Study Time (1 = low, 4 = high)", 1, 4, 2)
failures = st.number_input("Past Failures", min_value=0, max_value=5, value=0)
absences = st.number_input("Number of Absences", min_value=0, max_value=100, value=5)
g1 = st.number_input("G1 (First Period Grade)", min_value=0, max_value=20, value=12)
g2 = st.number_input("G2 (Second Period Grade)", min_value=0, max_value=20, value=13)

# Predict button
if st.button("Predict Final Grade"):
    input_data = pd.DataFrame(
        [[studytime, failures, absences, g1, g2]],
        columns=["studytime", "failures", "absences", "G1", "G2"]
    )

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Final Grade (G3): **{prediction:.2f}**")
