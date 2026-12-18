import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Message Intelligence System", page_icon="🚨", layout="centered")
st.title("🚨 Message Intelligence System")
st.write("Classify a message profile as **Legitimate** or **Spam** using the trained machine-learning model.")
st.caption("Educational demonstration using an illustrative synthetic dataset. Not for real banking, security, or moderation decisions.")

model_path = Path("models/best_model.joblib")
features_path = Path("models/feature_columns.joblib")

if not model_path.exists() or not features_path.exists():
    st.warning("Model files are not available yet. Run the notebook through the model-saving cell first.")
    st.stop()

model = joblib.load(model_path)
feature_columns = joblib.load(features_path)

st.subheader("Enter message features")
with st.form("prediction_form"):
    message_length = st.number_input("Message length", min_value=1, max_value=5000, value=100)
    special_chars = st.number_input("Number of special characters", min_value=0, max_value=1000, value=3)
    url_count = st.number_input("Number of URLs", min_value=0, max_value=50, value=0)
    keyword_score = st.slider("Keyword frequency score", 0.0, 10.0, 2.0, 0.1)
    sender_score = st.slider("Sender activity score", 0.0, 10.0, 5.0, 0.1)
    hour = st.slider("Hour of day", 0, 23, 12)
    day = st.selectbox("Day of week (0 = Monday)", list(range(7)), index=2)
    submitted = st.form_submit_button("Predict message category")

if submitted:
    sample = pd.DataFrame([{
        "Message_Length": message_length,
        "Special_Character_Count": special_chars,
        "URL_Count": url_count,
        "Keyword_Frequency_Score": keyword_score,
        "Sender_Activity_Score": sender_score,
        "Hour_Of_Day": hour,
        "Day_Of_Week": day
    }])[feature_columns]
    prediction = int(model.predict(sample)[0])
    probability = model.predict_proba(sample)[0][1]
    if prediction == 1:
        st.error("Prediction: Spam Message")
    else:
        st.success("Prediction: Legitimate Message")
    st.metric("Estimated spam probability", f"{probability:.1%}")
    st.progress(float(probability))
    st.info("This is a model estimate from an educational synthetic-data project, not a guarantee.")
