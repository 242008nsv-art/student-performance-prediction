import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Predictor", layout="centered")
st.title("Student Performance Prediction System")
st.write("Enter student metrics to predict performance tier and get study recommendations.")

model = joblib.load("model.pkl")

attendance = st.slider("Attendance (%)", 0, 100, 80)
study_hours = st.slider("Daily Study Hours", 0.0, 10.0, 3.0, 0.5)
internal_marks = st.slider("Internal Marks (out of 100)", 0, 100, 72)
participation = st.selectbox("Class Participation (1=Low, 5=High)", [1, 2, 3, 4, 5], index=2)
prev_score = st.slider("Previous Exam Score (%)", 0, 100, 70)

if st.button("Predict Performance"):
    features = np.array([[attendance, study_hours, internal_marks, participation, prev_score]])
    prediction = model.predict(features)[0]
    probs = model.predict_proba(features)[0]

    st.subheader(f"Predicted Tier: {prediction}")

    prob_df = pd.DataFrame({
        "Tier": model.classes_,
        "Probability": np.round(probs * 100, 1)
    })
    st.bar_chart(prob_df.set_index("Tier"))

    st.subheader("Recommendations")
    tips = []
    if attendance < 75:
        tips.append("Increase attendance above 75% to avoid shortage penalties and catch core lectures.")
    if study_hours < 2.5:
        tips.append("Add at least 1–1.5 hours of daily focused revision and past-paper practice.")
    if internal_marks < 65:
        tips.append("Review weak lab/assignment topics with faculty or peer study groups before finals.")
    if participation <= 2:
        tips.append("Ask one question per class or submit doubts after lectures to boost active recall.")
    if not tips:
        tips.append("Strong profile—maintain your current routine and focus on timed mock tests.")

    for tip in tips:
        st.write(f"- {tip}")
