import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Disease Dataset Classifier", page_icon="📊")
st.title("Heart Disease Dataset Classification")
st.warning(
    "Educational demonstration only. This is not a medical diagnostic tool. "
    "Do not use it for healthcare decisions or enter real patient information."
)

bundle = joblib.load("heart_disease_model.joblib")
model = bundle["model"]
feature_columns = bundle["feature_columns"]

st.write("Enter values using the UCI dataset's feature definitions and category codes.")
with st.form("prediction_form"):
    age = st.number_input("age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("sex (dataset code)", [0, 1])
    cp = st.selectbox("cp (dataset category)", [1, 2, 3, 4])
    trestbps = st.number_input("trestbps", min_value=0, value=130)
    chol = st.number_input("chol", min_value=0, value=240)
    fbs = st.selectbox("fbs (dataset category)", [0, 1])
    restecg = st.selectbox("restecg (dataset category)", [0, 1, 2])
    thalach = st.number_input("thalach", min_value=0, value=150)
    exang = st.selectbox("exang (dataset category)", [0, 1])
    oldpeak = st.number_input("oldpeak", value=1.0, step=0.1)
    slope = st.selectbox("slope (dataset category)", [1, 2, 3])
    ca = st.selectbox("ca (dataset category)", [0, 1, 2, 3])
    thal = st.selectbox("thal (dataset category)", [3, 6, 7])
    submitted = st.form_submit_button("Classify sample")

if submitted:
    row = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "restecg": restecg,
        "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
        "slope": slope, "ca": ca, "thal": thal
    }
    input_df = pd.DataFrame([row]).reindex(columns=feature_columns)
    pred = int(model.predict(input_df)[0])
    st.subheader("Dataset class output")
    st.write("Positive dataset class (1)" if pred == 1 else "Negative dataset class (0)")
    st.caption("The class output is not a diagnosis or an estimate of an individual's medical risk.")
