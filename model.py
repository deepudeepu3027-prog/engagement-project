import joblib
import pandas as pd
import streamlit as st

st.title("Online Learning Engagement Prediction System")
st.write("Welcome to my BCA Final Year Project!")
model = joblib.load("models/model.joblib")

st.header("Student Details")
name = st.text_input("Enter Student Name")
values = {
    "study_hours_weekly": st.number_input("Study hours per week", 0.0, 100.0, 10.0),
    "login_frequency_weekly": st.number_input("Logins per week", 0, 14, 7),
    "avg_session_duration_min": st.number_input("Average session (minutes)", 0.0, 120.0, 35.0),
    "video_watch_time_min": st.number_input("Video watch time (minutes)", 0.0, 800.0, 250.0),
    "assignments_submitted": st.number_input("Assignments submitted", 0, 9, 4),
    "forum_posts": st.number_input("Forum posts", 0, 14, 3),
    "quiz_attempts": st.number_input("Quiz attempts", 1, 7, 4),
    "avg_quiz_score": st.number_input("Average quiz score", 0.0, 100.0, 60.0),
    "attendance_rate": st.number_input("Attendance (%)", 0, 100, 70) / 100,
}

if st.button("Predict"):
    result = model.predict(pd.DataFrame([values]))[0]
    message = f"{name or 'This student'}: {result} engagement"
    if result == "Low":
        st.error(message)
    elif result == "Medium":
        st.warning(message)
    else:
        st.success(message)