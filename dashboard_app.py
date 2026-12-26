import altair as alt
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Online Learning Engagement", page_icon="🎓", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"] {background:#0b1f4d;}
[data-testid="stSidebar"] * {color:white;}
.card {border-radius:12px; padding:18px; color:#0b1f4d;}
.card b {font-size:32px; display:block;}
</style>""", unsafe_allow_html=True)

LEVELS = ["High", "Medium", "Low"]
FEATURES = ["study_hours_weekly", "login_frequency_weekly", "avg_session_duration_min",
            "video_watch_time_min", "assignments_submitted", "forum_posts",
            "quiz_attempts", "avg_quiz_score", "attendance_rate"]

@st.cache_data
def load_data():
    df = pd.read_csv(next(Path(".").rglob("cleaned_student_engagement.csv")))
    df[FEATURES] = df[FEATURES].clip(lower=0)
    df["avg_quiz_score"] = df["avg_quiz_score"].clip(upper=100)
    df["level"] = pd.qcut(df["engagement_score"], 3, labels=["Low", "Medium", "High"]).astype(str)
    return df

df = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["level"], test_size=0.2, stratify=df["level"], random_state=42)

@st.cache_resource
def train_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)

model = train_model()

st.sidebar.title("🎓 Online Learning Engagement Prediction System")
page = st.sidebar.radio("Menu", ["Dashboard", "Predict Engagement", "Student Records",
                                 "Model Performance", "About Project"])

def predict_form():
    st.subheader("🚀 Predict Student Engagement")
    a, b = st.columns(2)
    values = {
        "study_hours_weekly": a.number_input("Study hours per week", 0.0, 100.0, 10.0),
        "login_frequency_weekly": b.number_input("Logins per week", 0, 14, 7),
        "avg_session_duration_min": a.number_input("Session minutes", 0.0, 120.0, 35.0),
        "video_watch_time_min": b.number_input("Video minutes", 0.0, 800.0, 250.0),
        "assignments_submitted": a.number_input("Assignments submitted", 0, 9, 4),
        "forum_posts": b.number_input("Forum posts", 0, 14, 3),
        "quiz_attempts": a.number_input("Quiz attempts", 1, 7, 4),
        "avg_quiz_score": b.number_input("Quiz score", 0.0, 100.0, 60.0),
        "attendance_rate": a.number_input("Attendance (%)", 0, 100, 70) / 100,
    }
    if st.button("Predict Engagement", type="primary"):
        result = model.predict(pd.DataFrame([values]))[0]
        show = {"Low": st.error, "Medium": st.warning, "High": st.success}[result]
        show(f"{result} Engagement")

def scores():
    predicted = model.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, predicted, average="macro")
    cols = st.columns(4)
    for col, name, value in zip(cols, ["Accuracy", "Precision", "Recall", "F1 Score"],
                                [accuracy_score(y_test, predicted), p, r, f]):
        col.metric(name, f"{value:.1%}")

def bar(data, x, y):
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X(x, sort=LEVELS), y=y,
        color=alt.Color(x, legend=None, scale=alt.Scale(
            domain=LEVELS, range=["#16a34a", "#f59e0b", "#ef4444"])))
    st.altair_chart(chart, width="stretch")

if page == "Dashboard":
    st.title("📈 Student Engagement Dashboard")
    share = df["level"].value_counts(normalize=True)
    cards = [("Total Students", f"{len(df):,}", "#dbeafe"),
             ("High Engagement", f"{share['High']:.0%}", "#dcfce7"),
             ("Medium Engagement", f"{share['Medium']:.0%}", "#ffedd5"),
             ("Low Engagement", f"{share['Low']:.0%}", "#fee2e2")]
    for col, (title, value, color) in zip(st.columns(4), cards):
        col.markdown(f'<div class="card" style="background:{color}">{title}<b>{value}</b></div>',
                     unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        means = df.groupby("level")[["study_hours_weekly", "assignments_submitted"]].mean().reset_index()
        a, b = st.columns(2)
        with a:
            st.subheader("Study hours")
            bar(means, "level:N", "study_hours_weekly:Q")
        with b:
            st.subheader("Assignments")
            bar(means, "level:N", "assignments_submitted:Q")
        st.subheader("⭐ Model Performance")
        scores()
    with right:
        predict_form()
elif page == "Predict Engagement":
    predict_form()
elif page == "Student Records":
    st.title("Student Records")
    level = st.selectbox("Engagement level", LEVELS)
    st.dataframe(df[df["level"] == level].head(500))
elif page == "Model Performance":
    st.title("Model Performance")
    scores()
else:
    st.title("About Project")
    st.write("BCA Final Year Project: predicts Low, Medium or High engagement "
             "from online learning activity, using Logistic Regression.")
