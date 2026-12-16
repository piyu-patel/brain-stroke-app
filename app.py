"""app.py - Brain Stroke Risk Prediction (Streamlit).   Run:  streamlit run app.py"""
import pickle
from pathlib import Path

import streamlit as st

from stroke_logic import GENDER, SMOKING, build_row, risk_band

HERE = Path(__file__).parent
JSON_MODEL = HERE / "stroke_model.json"   # preferred: XGBoost's own format, works across versions
PKL_MODEL = HERE / "stroke_model.pkl"     # fallback: your original pickle file

st.set_page_config(page_title="Brain Stroke Risk Prediction", page_icon="🧠", layout="centered")


@st.cache_resource
def load_model():
    if JSON_MODEL.exists():
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(str(JSON_MODEL))
        return model
    if PKL_MODEL.exists():
        with open(PKL_MODEL, "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError("Put stroke_model.json (or stroke_model.pkl) next to app.py.")


st.title("🧠 Brain Stroke Risk Prediction")
st.caption("Enter the person's details to get a stroke risk score from the model.")

try:
    model = load_model()
except Exception as exc:
    st.error("The model could not be loaded. See the details below.")
    st.exception(exc)
    st.info("Most common fix: re-save the model from your notebook with "
            "`model.save_model('stroke_model.json')`, then copy that file next to app.py.")
    st.stop()

with st.form("patient_form"):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", list(GENDER))
        age = st.number_input("Age", min_value=18, max_value=100, value=50)
        hypertension = st.selectbox("Hypertension (high blood pressure)", ["No", "Yes"])
        heart_disease = st.selectbox("Heart disease", ["No", "Yes"])
    with c2:
        glucose = st.number_input("Average glucose level (mg/dL)", min_value=50.0,
                                  max_value=300.0, value=100.0, step=1.0)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        smoking = st.selectbox("Smoking status", list(SMOKING))
    submitted = st.form_submit_button("Predict stroke risk", type="primary")

if submitted:
    row = build_row(gender, age, hypertension == "Yes", heart_disease == "Yes",
                    glucose, bmi, smoking)
    score = float(model.predict_proba(row)[0][1])
    level = risk_band(score)

    st.subheader(f"Risk level: {level}")
    st.progress(min(max(score, 0.0), 1.0), text=f"Model score: {score:.0%}")
    if level == "High":
        st.error("High risk. Please consult a doctor.")
    elif level == "Moderate":
        st.warning("Moderate risk. A health check-up is recommended.")
    else:
        st.success("Low risk. Keep up a healthy lifestyle.")

    with st.expander("Values sent to the model"):
        st.dataframe(row)

st.divider()
st.caption("Educational project only. This is not a medical diagnosis. "
           "Always consult a qualified doctor.")
