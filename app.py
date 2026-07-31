"""
RotaHack24 - AI Healthcare Early Disease Detection Platform
Streamlit app: symptom questionnaire -> ML/rule-based risk prediction
-> SHAP explainability -> hospital recommendation -> clinician dashboard
-> staff accounts (Doctor/Nurse/Admin) with admin approval workflow.

Run locally:  streamlit run app.py
Deploy free:  push to GitHub, then deploy on share.streamlit.io
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

from rule_engine import dengue_risk, malaria_risk, cholera_risk, rabies_risk, risk_label
import auth

st.set_page_config(page_title="AI Health Screening", page_icon="🩺", layout="centered")

# ---------------------------------------------------------------------------
# Load translations & hospitals
# ---------------------------------------------------------------------------
with open("translations.json", "r", encoding="utf-8") as f:
    TRANSLATIONS = json.load(f)

with open("hospitals.json", "r", encoding="utf-8") as f:
    HOSPITAL_DATA = json.load(f)
    HOSPITALS = HOSPITAL_DATA["hospitals"]
    EMERGENCY_NUMBERS = HOSPITAL_DATA.get("emergency_numbers", {})

SUBMISSIONS_FILE = "submissions.csv"

# Ensure a default admin account exists
auth.seed_admin()

# ---------------------------------------------------------------------------
# Load models (cached so they only load once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_diabetes_model():
    model = joblib.load("models/diabetes_model.pkl")
    features = joblib.load("models/diabetes_features.pkl")
    explainer = joblib.load("models/diabetes_explainer.pkl")
    return model, features, explainer

@st.cache_resource
def load_heart_model():
    model = joblib.load("models/heart_model.pkl")
    features = joblib.load("models/heart_features.pkl")
    explainer = joblib.load("models/heart_explainer.pkl")
    return model, features, explainer

diabetes_model, diabetes_features, diabetes_explainer = load_diabetes_model()
heart_model, heart_features, heart_explainer = load_heart_model()

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.role = None

# ---------------------------------------------------------------------------
# Sidebar: language selection
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 Settings")
lang_choice = st.sidebar.selectbox(
    "Select Language / Sarudza Mutauro / Khetha Ulimi",
    options=["en", "sn", "nd"],
    format_func=lambda x: {"en": "English", "sn": "chiShona", "nd": "isiNdebele"}[x],
)
T = TRANSLATIONS[lang_choice]

st.sidebar.divider()

# ---------------------------------------------------------------------------
# Sidebar: navigation depends on login state
# ---------------------------------------------------------------------------
if st.session_state.logged_in:
    st.sidebar.success(f"{T['logged_in_as']}: **{st.session_state.username}** ({st.session_state.role})")

    with st.sidebar.expander(T["change_password"]):
        old_pw = st.text_input(T["old_password"], type="password", key="cp_old")
        new_pw = st.text_input(T["new_password"], type="password", key="cp_new")
        confirm_pw = st.text_input(T["confirm_new_password"], type="password", key="cp_confirm")
        if st.button(T["update_password_btn"], key="cp_submit"):
            if new_pw != confirm_pw:
                st.error(T["passwords_dont_match"])
            elif not old_pw or not new_pw:
                st.warning("Please fill in all fields.")
            else:
                success, msg_key = auth.change_password(st.session_state.username, old_pw, new_pw)
                if success:
                    st.success(T[msg_key])
                else:
                    st.error(T[msg_key])

    if st.sidebar.button(T["logout"]):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.session_state.role = None
        st.rerun()

    if st.session_state.role == "admin":
        nav_options = [T["screening_tool"], T["admin_panel"]]
    else:  # doctor or nurse
        nav_options = [T["screening_tool"], T["doctor_dashboard"]]
else:
    nav_options = [T["screening_tool"], T["staff_login"]]

page = st.sidebar.radio("Navigate", nav_options)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_submission(condition, risk_percent, risk_level):
    row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "condition": condition,
        "risk_percent": risk_percent,
        "risk_level": risk_level,
    }])
    if os.path.exists(SUBMISSIONS_FILE):
        row.to_csv(SUBMISSIONS_FILE, mode="a", header=False, index=False)
    else:
        row.to_csv(SUBMISSIONS_FILE, index=False)


def show_recommendation(risk_percent, level):
    st.subheader(T["recommendation"])
    if level == "High":
        st.error(f"🔴 {T['high_risk_msg']}")
    elif level == "Moderate":
        st.warning(f"🟠 {T['moderate_risk_msg']}")
    else:
        st.success(f"🟢 {T['low_risk_msg']}")

    if level in ("High", "Moderate"):
        st.subheader(T["nearest_hospitals"])
        df_h = pd.DataFrame(HOSPITALS).sort_values("distance_km")
        df_h_display = df_h[["name", "type", "location", "phone", "distance_km"]]
        st.dataframe(df_h_display, use_container_width=True, hide_index=True)

        amb = EMERGENCY_NUMBERS.get("ambulance_national", "994")
        emg = EMERGENCY_NUMBERS.get("national_all_emergencies", "999")
        st.caption(f"🚑 National Ambulance: {amb}  |  🆘 All Emergencies: {emg}")


def show_shap_explanation(explainer, features, input_df, class_index=1):
    shap_values = explainer.shap_values(input_df)
    if isinstance(shap_values, list):
        values = shap_values[class_index][0]
    else:
        values = shap_values[0]

    contrib = pd.DataFrame({"feature": features, "impact": values})
    contrib["abs_impact"] = contrib["impact"].abs()
    contrib = contrib.sort_values("abs_impact", ascending=False).head(5)

    st.subheader(T["why_this_result"])
    st.caption(T["top_factors"])
    st.bar_chart(contrib.set_index("feature")["impact"])
    for _, row in contrib.iterrows():
        direction = "increased" if row["impact"] > 0 else "decreased"
        st.write(f"- **{row['feature']}** {direction} the risk score")


# ===========================================================================
# PAGE: SCREENING TOOL (public, no login needed)
# ===========================================================================
if page == T["screening_tool"]:
    st.title(T["title"])
    st.caption(T["subtitle"])
    st.info(f"ℹ️ {T['disclaimer']}")

    condition = st.selectbox(
        T["select_condition"],
        options=["diabetes", "heart_disease", "dengue", "malaria", "cholera", "rabies"],
        format_func=lambda x: T[x],
    )

    st.divider()

    if condition == "diabetes":
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input(T["pregnancies"], 0, 20, 1)
            glucose = st.number_input(T["glucose"], 0, 300, 120)
            blood_pressure = st.number_input(T["blood_pressure"], 0, 200, 70)
            skin_thickness = st.number_input(T["skin_thickness"], 0, 100, 20)
        with col2:
            insulin = st.number_input(T["insulin"], 0, 900, 80)
            bmi = st.number_input(T["bmi"], 0.0, 70.0, 25.0)
            pedigree = st.number_input(T["diabetes_pedigree"], 0.0, 2.5, 0.5)
            age = st.number_input(T["age"], 1, 120, 30)

        if st.button(T["check_risk"], type="primary"):
            input_df = pd.DataFrame([[
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, pedigree, age
            ]], columns=diabetes_features)

            proba = diabetes_model.predict_proba(input_df)[0][1]
            risk_percent = round(proba * 100, 1)
            level, emoji = risk_label(risk_percent)

            st.metric(T["risk_score"], f"{risk_percent}% {emoji}")
            show_shap_explanation(diabetes_explainer, diabetes_features, input_df)
            show_recommendation(risk_percent, level)
            save_submission("Diabetes", risk_percent, level)

    elif condition == "heart_disease":
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input(T["age"], 1, 120, 45)
            sex = st.selectbox(T["sex"], options=[1, 0], format_func=lambda x: T["male"] if x == 1 else T["female"])
            cp = st.slider(T["chest_pain_type"], 0, 3, 1)
            trestbps = st.number_input(T["resting_bp"], 80, 220, 120)
            chol = st.number_input(T["cholesterol"], 100, 600, 200)
            fbs = st.selectbox(T["fasting_blood_sugar"], options=[0, 1], format_func=lambda x: T["yes"] if x == 1 else T["no"])
            restecg = st.slider(T["resting_ecg"], 0, 2, 1)
        with col2:
            thalach = st.number_input(T["max_heart_rate"], 60, 250, 150)
            exang = st.selectbox(T["exercise_angina"], options=[0, 1], format_func=lambda x: T["yes"] if x == 1 else T["no"])
            oldpeak = st.number_input(T["st_depression"], 0.0, 10.0, 1.0)
            slope = st.slider("Slope", 0, 2, 1)
            ca = st.slider("Major vessels (ca)", 0, 4, 0)
            thal = st.slider("Thal", 0, 3, 2)

        if st.button(T["check_risk"], type="primary"):
            input_df = pd.DataFrame([[
                age, sex, cp, trestbps, chol, fbs, restecg,
                thalach, exang, oldpeak, slope, ca, thal
            ]], columns=heart_features)

            proba = heart_model.predict_proba(input_df)[0][1]
            risk_percent = round(proba * 100, 1)
            level, emoji = risk_label(risk_percent)

            st.metric(T["risk_score"], f"{risk_percent}% {emoji}")
            show_shap_explanation(heart_explainer, heart_features, input_df)
            show_recommendation(risk_percent, level)
            save_submission("Heart Disease", risk_percent, level)

    elif condition == "dengue":
        symptoms = {}
        for key in ["high_fever", "severe_headache", "pain_behind_eyes",
                    "joint_muscle_pain", "skin_rash", "nausea_vomiting", "mild_bleeding"]:
            symptoms[key] = st.checkbox(T[key])

        if st.button(T["check_risk"], type="primary"):
            risk_percent, contributions = dengue_risk(symptoms)
            level, emoji = risk_label(risk_percent)

            st.metric(T["risk_score"], f"{risk_percent}% {emoji}")
            st.subheader(T["why_this_result"])
            st.caption("Transparent weighted score based on WHO clinical symptom guidance.")
            if contributions:
                contrib_df = pd.DataFrame(contributions, columns=["Symptom", "Weight"])
                contrib_df["Symptom"] = contrib_df["Symptom"].apply(lambda k: T.get(k, k))
                st.bar_chart(contrib_df.set_index("Symptom"))
            else:
                st.write("No symptoms selected.")

            show_recommendation(risk_percent, level)
            save_submission("Dengue", risk_percent, level)

    elif condition == "malaria":
        symptoms = {}
        for key in ["high_fever", "chills_shivering", "sweating",
                    "headache", "nausea_vomiting", "body_ache", "fatigue"]:
            symptoms[key] = st.checkbox(T[key])

        if st.button(T["check_risk"], type="primary"):
            risk_percent, contributions = malaria_risk(symptoms)
            level, emoji = risk_label(risk_percent)

            st.metric(T["risk_score"], f"{risk_percent}% {emoji}")
            st.subheader(T["why_this_result"])
            st.caption("Transparent weighted score based on WHO clinical symptom guidance.")
            if contributions:
                contrib_df = pd.DataFrame(contributions, columns=["Symptom", "Weight"])
                contrib_df["Symptom"] = contrib_df["Symptom"].apply(lambda k: T.get(k, k))
                st.bar_chart(contrib_df.set_index("Symptom"))
            else:
                st.write("No symptoms selected.")

            show_recommendation(risk_percent, level)
            save_submission("Malaria", risk_percent, level)

    elif condition == "cholera":
        symptoms = {}
        for key in ["watery_diarrhea", "vomiting", "severe_dehydration",
                    "muscle_cramps", "rapid_weak_pulse"]:
            symptoms[key] = st.checkbox(T[key])

        if st.button(T["check_risk"], type="primary"):
            risk_percent, contributions = cholera_risk(symptoms)
            level, emoji = risk_label(risk_percent)

            st.metric(T["risk_score"], f"{risk_percent}% {emoji}")
            st.subheader(T["why_this_result"])
            st.caption("Transparent weighted score based on WHO/MSF clinical guidance.")
            if contributions:
                contrib_df = pd.DataFrame(contributions, columns=["Symptom", "Weight"])
                contrib_df["Symptom"] = contrib_df["Symptom"].apply(lambda k: T.get(k, k))
                st.bar_chart(contrib_df.set_index("Symptom"))
            else:
                st.write("No symptoms selected.")

            show_recommendation(risk_percent, level)
            save_submission("Cholera", risk_percent, level)

    elif condition == "rabies":
        st.warning("⚠️ " + T["rabies_urgent_msg"])
        symptoms = {}
        for key in ["animal_bite_scratch", "unprovoked_animal_attack", "wound_not_washed",
                    "tingling_at_wound", "fever_after_bite", "hydrophobia_agitation"]:
            symptoms[key] = st.checkbox(T[key])

        if st.button(T["check_risk"], type="primary"):
            risk_percent, contributions, force_urgent = rabies_risk(symptoms)
            level, emoji = risk_label(risk_percent)

            # Any reported bite/scratch overrides the numeric score - rabies
            # exposure always needs urgent PEP evaluation regardless of
            # how mild the symptom checklist looks.
            if force_urgent:
                level = "High"

            st.metric(T["risk_score"], f"{risk_percent}% {emoji}")
            if force_urgent:
                st.error("🔴 " + T["rabies_urgent_msg"])

            st.subheader(T["why_this_result"])
            st.caption("Transparent weighted score based on WHO clinical/PEP guidance.")
            if contributions:
                contrib_df = pd.DataFrame(contributions, columns=["Symptom", "Weight"])
                contrib_df["Symptom"] = contrib_df["Symptom"].apply(lambda k: T.get(k, k))
                st.bar_chart(contrib_df.set_index("Symptom"))
            else:
                st.write("No symptoms selected.")

            show_recommendation(risk_percent, level)
            save_submission("Rabies", risk_percent, level)

# ===========================================================================
# PAGE: STAFF LOGIN / SIGN UP (only shown when logged out)
# ===========================================================================
elif page == T["staff_login"]:
    st.title("👤 " + T["staff_login"])

    tab_login, tab_signup = st.tabs([T["login"], T["signup"]])

    with tab_login:
        login_user = st.text_input(T["username"], key="login_user")
        login_pass = st.text_input(T["password"], type="password", key="login_pass")
        if st.button(T["login_btn"], type="primary"):
            success, msg_key, role = auth.verify_login(login_user, login_pass)
            if success:
                st.session_state.logged_in = True
                st.session_state.username = login_user
                st.session_state.role = role
                st.success(T[msg_key])
                st.rerun()
            else:
                st.error(T[msg_key])

    with tab_signup:
        st.caption("Requests are reviewed and approved by an Admin before you can log in.")
        new_user = st.text_input(T["username"], key="signup_user")
        new_pass = st.text_input(T["password"], type="password", key="signup_pass")
        requested_role = st.selectbox(
            T["requested_role"],
            options=["doctor", "nurse"],
            format_func=lambda x: T["doctor_role"] if x == "doctor" else T["nurse_role"],
        )
        if st.button(T["create_account_btn"], type="primary"):
            if new_user and new_pass:
                success, msg_key = auth.create_account(new_user, new_pass, requested_role)
                if success:
                    st.success(T[msg_key])
                else:
                    st.error(T[msg_key])
            else:
                st.warning("Please fill in both a username and password.")

# ===========================================================================
# PAGE: CLINICIAN DASHBOARD (doctor / nurse only)
# ===========================================================================
elif page == T["doctor_dashboard"]:
    st.title("👨‍⚕️ " + T["doctor_dashboard"])
    if os.path.exists(SUBMISSIONS_FILE):
        df_sub = pd.read_csv(SUBMISSIONS_FILE)
        df_sub = df_sub.sort_values("timestamp", ascending=False)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Screenings", len(df_sub))
        col2.metric("High Risk Cases", len(df_sub[df_sub["risk_level"] == "High"]))
        col3.metric("Conditions Tracked", df_sub["condition"].nunique())

        st.dataframe(df_sub, use_container_width=True)
        st.bar_chart(df_sub["condition"].value_counts())
    else:
        st.info(T["no_submissions"])

# ===========================================================================
# PAGE: ADMIN PANEL (admin only)
# ===========================================================================
elif page == T["admin_panel"]:
    st.title("🛡️ " + T["admin_panel"])

    st.subheader(T["pending_accounts"])
    pending = auth.get_pending_accounts()
    if pending:
        for uname, udata in pending.items():
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
                c1.write(f"**{uname}**")
                c2.write(f"Requested: {udata['requested_role']}")
                if c3.button(T["approve"], key=f"approve_{uname}"):
                    auth.approve_account(uname)
                    st.rerun()
                if c4.button(T["reject"], key=f"reject_{uname}"):
                    auth.reject_account(uname)
                    st.rerun()
    else:
        st.info(T["no_pending"])

    st.divider()
    st.subheader(T["all_accounts"])
    all_accounts = auth.get_all_accounts()
    if all_accounts:
        rows = []
        for uname, udata in all_accounts.items():
            rows.append({
                T["username"]: uname,
                T["role"]: udata["role"],
                T["status"]: udata["status"],
                T["last_login"]: udata["last_login"] or T["never"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.caption(T["delegate_role"])
        non_admin_users = [u for u, d in all_accounts.items() if d["role"] != "admin"]
        if non_admin_users:
            colA, colB, colC = st.columns([2, 2, 1])
            target_user = colA.selectbox(T["username"], options=non_admin_users, key="delegate_user")
            new_role = colB.selectbox(
                T["role"], options=["doctor", "nurse"],
                format_func=lambda x: T["doctor_role"] if x == "doctor" else T["nurse_role"],
                key="delegate_role_select",
            )
            if colC.button(T["delegate_role"], key="delegate_btn"):
                auth.delegate_role(target_user, new_role)
                st.success(f"{target_user} → {new_role}")
                st.rerun()
