# ─────────────────────────────────────────────
#  app.py  —  Student Dropout Prediction App
#  Run: streamlit run app.py
# ─────────────────────────────────────────────

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st

from preprocessing import run_preprocessing, build_prediction_sample
from models import train_logistic_regression
from config import DATA_PATH


st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Student Dropout Prediction")
st.markdown("Fill in the student details below and click **Predict** to see the result.")
st.markdown("---")


@st.cache_resource
def load_and_train():
    X_train, X_test, y_train, y_test, preprocessor, X_fit, X_test_fit = run_preprocessing()
    pipeline, best_C, _, _ = train_logistic_regression(X_fit, y_train)
    test_acc = pipeline.score(X_test_fit, y_test)
    return pipeline, preprocessor, X_train, best_C, test_acc


with st.spinner("Training model on dataset…"):
    try:
        model, preprocessor, X_train, best_C, test_acc = load_and_train()
        st.success(f"Model ready — Accuracy: **{test_acc:.1%}**  |  Best C = {best_C}")
    except Exception as e:
        st.error(f"Could not load model: {e}")
        st.info(f"Make sure your data file exists at: `{DATA_PATH}`")
        st.stop()

st.markdown("---")

st.markdown("### 📝 Student Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Semester 1**")
    approved_1 = st.number_input("Units Approved", min_value=0, max_value=30, value=5, key="a1")
    enrolled_1 = st.number_input("Units Enrolled", min_value=0, max_value=30, value=6, key="e1")
    grade_1 = st.number_input("Average Grade", min_value=0.0, max_value=20.0, value=12.0, step=0.1, key="g1")
    evals_1 = st.number_input("Evaluations Taken", min_value=0, max_value=30, value=6, key="ev1")

with col2:
    st.markdown("**Semester 2**")
    approved_2 = st.number_input("Units Approved", min_value=0, max_value=30, value=5, key="a2")
    enrolled_2 = st.number_input("Units Enrolled", min_value=0, max_value=30, value=6, key="e2")
    grade_2 = st.number_input("Average Grade", min_value=0.0, max_value=20.0, value=12.0, step=0.1, key="g2")
    evals_2 = st.number_input("Evaluations Taken", min_value=0, max_value=30, value=6, key="ev2")

st.markdown("**Financial & Personal**")
col3, col4 = st.columns(2)
with col3:
    debtor = st.selectbox("Has Debt?", ["No", "Yes"])
    tuition_ok = st.selectbox("Tuition Up to Date?", ["Yes", "No"])
with col4:
    scholarship = st.selectbox("Scholarship Holder?", ["No", "Yes"])
    age = st.slider("Age at Enrollment", 17, 60, 20)

st.markdown("---")

if st.button("Predict", use_container_width=True):

    apr1 = approved_1 / enrolled_1 if enrolled_1 > 0 else 0
    apr2 = approved_2 / enrolled_2 if enrolled_2 > 0 else 0
    fin_risk = int(debtor == "Yes" or tuition_ok == "No")
    total_app = approved_1 + approved_2
    avg_grade = (grade_1 + grade_2) / 2
    total_ev = evals_1 + evals_2
    grade_trend = grade_2 - grade_1
    grade_x_appr = avg_grade * total_app
    eval_to_appr = total_app / total_ev if total_ev > 0 else 0
    risk_x_appr = fin_risk * apr2

    overrides = {
        "Approval_Rate_1sem": apr1,
        "Approval_Rate_2sem": apr2,
        "Financial_Risk": fin_risk,
        "Total_Approved": total_app,
        "Avg_Grade": avg_grade,
        "Total_Evaluations": total_ev,
        "Grade_Trend": grade_trend,
        "Grade_x_Approved": grade_x_appr,
        "Eval_to_Approved": eval_to_appr,
        "Risk_x_Approval": risk_x_appr,
        "Scholarship holder": int(scholarship == "Yes"),
        "Age at enrollment": age,
        "Debtor": int(debtor == "Yes"),
        "Tuition fees up to date": int(tuition_ok == "Yes"),
    }
    sample = build_prediction_sample(preprocessor, X_train, overrides)
    clf = model.named_steps["model"]

    prob = clf.predict_proba(sample)[0]
    prediction = clf.predict(sample)[0]

    st.markdown("---")
    st.markdown("## Result")

    if prediction == 1:
        st.success("### This student is likely to GRADUATE")
    else:
        st.error("### This student is at risk of DROPPING OUT")

    col_a, col_b = st.columns(2)
    col_a.metric("Graduate Probability", f"{prob[1]:.1%}")
    col_b.metric("Dropout Probability", f"{prob[0]:.1%}")
    st.progress(float(prob[1]), text=f"Graduate confidence: {prob[1]:.1%}")

    st.markdown("### Key Indicators")
    indicators = {
        "Approval Rate Sem 1": f"{apr1:.0%}",
        "Approval Rate Sem 2": f"{apr2:.0%}",
        "Average Grade": f"{avg_grade:.1f} / 20",
        "Grade Trend": f"{'+' if grade_trend >= 0 else ''}{grade_trend:.1f}",
        "Financial Risk": "Yes" if fin_risk else "No",
    }
    st.table(pd.DataFrame(indicators.items(), columns=["Indicator", "Value"]))

st.markdown("---")
st.caption("Student Dropout Prediction · Logistic Regression · Built with Streamlit")
