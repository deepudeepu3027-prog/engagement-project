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
.hero {background:linear-gradient(120deg,#0b1f4d,#2563eb); padding:40px; border-radius:16px; margin-bottom:24px;}
.hero h1, .hero p {color:white; margin:0;}
.card {border-radius:14px; padding:20px; color:#0b1f4d; min-height:130px; margin-bottom:12px;}
.card b {font-size:26px; display:block; margin-bottom:6px;}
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

def banner(title, text):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)

def cards(items):
    colors = ["#dbeafe", "#dcfce7", "#ffedd5", "#fee2e2"]
    for col, (title, text), color in zip(st.columns(len(items)), items, colors):
        col.markdown(f'<div class="card" style="background:{color}"><b>{title}</b>{text}</div>',
                     unsafe_allow_html=True)

def predict_form():
    with st.container(border=True):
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
            "attendance_rate": a.number_input("Attendance (%)", 40, 100, 70) / 100,
        }
        if st.button("Predict Engagement", type="primary"):
            result = model.predict(pd.DataFrame([values]))[0]
            if result == "Low":
                st.error("Low Engagement: this student may need support soon.")
            elif result == "Medium":
                st.warning("Medium Engagement: encourage more regular activity.")
            else:
                st.success("High Engagement: this student is doing well.")

def scores():
    predicted = model.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, predicted, average="macro")
    values = [accuracy_score(y_test, predicted), p, r, f]
    for col, name, value in zip(st.columns(4), ["Accuracy", "Precision", "Recall", "F1 Score"], values):
        col.metric(name, f"{value:.1%}", border=True)

def bar(column, label):
    means = df.groupby("level", as_index=False)[column].mean()
    chart = alt.Chart(means).mark_bar().encode(
        x=alt.X("level:N", sort=LEVELS, title="Engagement", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{column}:Q", title=label),
        color=alt.Color("level:N", legend=None, scale=alt.Scale(
            domain=LEVELS, range=["#16a34a", "#f59e0b", "#ef4444"])))
    st.altair_chart(chart, width="stretch")

st.sidebar.title("🎓 Engagement Predictor")
page = st.sidebar.radio("Menu", ["🏠 Home", "📈 Dashboard", "🚀 Predict", "📋 Student Records",
                                 "⭐ Model Performance", "ℹ️ About"])

if page == "🏠 Home":
    banner("Online Learning Engagement Prediction System",
           "Find students who may need support, using machine learning.")
    cards([("📊 Analyse", "See activity patterns of students on the Dashboard."),
           ("🚀 Predict", "Enter a student’s activity and get Low, Medium or High."),
           ("🤝 Support", "Use the result to help students early.")])
    st.subheader("How it works")
    st.write("1. Choose **Predict** in the menu.  \n2. Enter the student’s weekly activity.  \n"
             "3. Click **Predict Engagement** to see the result.")
elif page == "📈 Dashboard":
    banner("Student Engagement Dashboard", "An overview of all student records.")
    share = df["level"].value_counts(normalize=True)
    cards([(f"{len(df):,}", "Total students")] +
          [(f"{share[level]:.0%}", f"{level} engagement") for level in LEVELS])
    a, b = st.columns(2)
    with a:
        bar("study_hours_weekly", "Average study hours per week")
    with b:
        bar("assignments_submitted", "Average assignments submitted")
elif page == "🚀 Predict":
    banner("Predict Student Engagement", "Fill in the weekly activity below.")
    predict_form()
elif page == "📋 Student Records":
    banner("Student Records", "First 500 records of the chosen level.")
    level = st.selectbox("Engagement level", LEVELS)
    st.dataframe(df[df["level"] == level].head(500), hide_index=True)
elif page == "⭐ Model Performance":
    banner("Model Performance", "Tested on records not used for training.")
    scores()
    st.info("The scores are very high, probably because the dataset’s engagement score "
            "was calculated from these activity columns.")
else:
    banner("About the Project", "BCA (Data Science) Final Year Project")
    st.write("**Developed by:** Deepika M  \n**College:** St. Francis de Sales College (Autonomous)")
    st.write("**Method:** Logistic Regression  \n**Tools:** Python, pandas, scikit-learn, Streamlit")
