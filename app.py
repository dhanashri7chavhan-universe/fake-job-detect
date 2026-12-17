"""Streamlit app. Run after training:  streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🕵️")
st.title("Fake Job Posting Detector")
st.write("Paste a job posting to check if it looks fraudulent.")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

title = st.text_input("Job title")
description = st.text_area("Job description and requirements", height=250)
col1, col2, col3 = st.columns(3)
has_logo = col1.checkbox("Company logo present", value=True)
has_salary = col2.checkbox("Salary mentioned", value=True)
has_questions = col3.checkbox("Screening questions", value=False)

if st.button("Check posting"):
    if not description.strip():
        st.warning("Please paste a job description first.")
    else:
        row = pd.DataFrame(
            [{
                "text": f"{title} {description}".lower(),
                "no_salary": int(not has_salary),
                "telecommuting": 0,
                "has_company_logo": int(has_logo),
                "has_questions": int(has_questions),
            }]
        )
        prob_fake = model.predict_proba(row)[0][1]
        if prob_fake >= 0.5:
            st.error(f"Likely FAKE ({prob_fake:.0%} fraud probability)")
        else:
            st.success(f"Likely REAL ({1 - prob_fake:.0%} confidence)")
        st.caption("This is a student ML project, not a guarantee. "
                   "Always verify companies yourself.")
