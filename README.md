# 🩺 AI Healthcare Early Disease Detection Platform — Zimbabwe Edition

**Academic Project — Midlands State University**
*Built by Paul Makarimayi*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-None-lightgrey)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

A screening-support tool for communities with limited access to doctors,
localized for Zimbabwe. Users answer simple symptom/health questions and
receive a risk score, an explanation of *why* that score was given, and
guidance on where to go next — including real local hospital/clinic contact
details.

> ⚠️ **This is a screening/referral tool, not a diagnostic tool.** It never
> tells a user they "have" a disease — only their risk level and where to
> go next. Always consult a qualified healthcare professional.

🔗 **Live Demo:** _[add your Streamlit Cloud link here once deployed]_

---

## ✨ Features

- 📊 **Risk scoring** for Diabetes, Heart Disease, Dengue, Malaria, Cholera,
  and Rabies
- 🔍 **Explainable AI** — SHAP for the ML models, transparent WHO-informed
  weighted scoring for the rule-based conditions, so every prediction shows
  *why*
- 🏥 **Zimbabwe hospital/clinic recommendations** with real contact numbers
  (Parirenyatwa Group of Hospitals, Harare General/Sally Mugabe Central
  Hospital, Avondale Clinic, Arundel Hospital, Nkayi District Hospital) plus
  national emergency numbers (999 / 994)
- 🌐 **Multilingual support** — English, chiShona, and isiNdebele
- 👥 **Staff accounts** for Doctor, Nurse, and Admin roles:
  - Doctors/Nurses request an account → pending until reviewed
  - Admin approves/rejects requests, monitors login status, and can
    delegate/change a user's role between Doctor and Nurse
- 👨‍⚕️ **Clinician Dashboard** — Doctors/Nurses see all screenings submitted
  so far

---

## 📁 Project Structure

```
rotahack/
├── app.py                  # Main Streamlit application
├── train_models.py         # Trains the Diabetes + Heart Disease ML models
├── rule_engine.py          # Dengue/Malaria weighted symptom scoring
├── auth.py                 # Staff accounts: signup, login, admin approval, role delegation
├── translations.json       # English / chiShona / isiNdebele text
├── hospitals.json          # Zimbabwe hospitals/clinics with real contact numbers
├── requirements.txt        # Python dependencies
├── data/
│   ├── diabetes.csv        # Pima Indians Diabetes dataset
│   └── heart.csv           # UCI Heart Disease dataset
└── models/                 # Pre-trained models + SHAP explainers
    ├── diabetes_model.pkl
    ├── diabetes_features.pkl
    ├── diabetes_explainer.pkl
    ├── heart_model.pkl
    ├── heart_features.pkl
    └── heart_explainer.pkl
```

Models are **already trained and included** — no need to retrain to run
the app.

**Current model performance:**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Diabetes | 77.3% | 65.1% | 75.9% | 70.1% |
| Heart Disease | 82.0% | 77.5% | 93.9% | 84.9% |

---

## 👥 Staff Accounts (Doctor / Nurse / Admin)

A default **Admin** account is created automatically the first time the app
runs:

- **Username:** `admin`
- **Password:** `admin123`

⚠️ **Change this before any public/real deployment** — it's a demo
placeholder. Once logged in as any user (including admin), open the
**"Change Password"** panel in the sidebar to update it directly in the
app — no code editing required.

**Workflow:**
1. A doctor or nurse goes to **Staff Login → Request Staff Account**, picks
   their requested role, and submits.
2. The account sits as **pending** until an Admin reviews it.
3. Admin logs in → **Admin Panel** → **Approve** or **Reject**.
4. Admin Panel shows **all accounts** with role, status, and last login time.
5. Admin can **delegate/change a user's role** between Doctor and Nurse at
   any time.
6. Approved Doctors/Nurses log in and see the **Clinician Dashboard**;
   Admins see the **Admin Panel**.

**Storage note:** accounts are stored in a local `users.json` file. On
Streamlit Community Cloud, this resets on app restart/redeploy — fine for a
demo scenario. For a persistent real deployment, swap this for a proper
database (e.g. Supabase or PostgreSQL, both free-tier).

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9–3.11

### Installation

```bash
# 1. Clone this repository
git clone https://github.com/paulmakarimayi/AI-Healthcare-Early-Disease-Detection-Platform-v2.git
cd AI-Healthcare-Early-Disease-Detection-Platform-v2

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Retrain models
python train_models.py

# 5. Run the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## ☁️ Deployment (Free)

### Streamlit Community Cloud
1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select this repo → set main file to `app.py` → **Deploy**.
4. You'll get a public link like `https://your-app-name.streamlit.app`.

### Hugging Face Spaces (backup option)
1. Create a free account at [huggingface.co](https://huggingface.co).
2. Create a new **Space** → SDK: **Streamlit**.
3. Upload the same files or connect via git — auto-builds a public URL.

---

## ✅ Testing Checklist

| Test | Input | Expected Result |
|---|---|---|
| High diabetes risk | Glucose 180+, BMI 35+, Age 50+ | High risk, red message, hospital list |
| Low diabetes risk | Glucose 90, BMI 22, Age 25 | Low risk, green message |
| Heart disease | Vary chest pain type & max heart rate | Risk score and SHAP chart update |
| Dengue | Check "High fever" + "Joint/muscle pain" + "Skin rash" | ~50%+ risk, factors listed |
| Malaria | Check "Chills" + "High fever" + "Sweating" | High risk shown |
| Cholera | Check "Watery diarrhea" + "Severe dehydration" + "Rapid/weak pulse" | ~70%+ risk, high risk shown |
| Rabies (bite reported) | Check "Bitten/scratched by an animal" only | Score may show Moderate/Low, but result is forced to **High** with an urgent PEP message — this is intentional |
| Rabies (no bite) | Check only "Fever after bite" with no bite/scratch ticked | Low risk shown, no urgent override |
| Language switch | Sidebar → chiShona/isiNdebele | All labels translate |
| Hospital recommendation | Trigger any moderate/high risk result | Parirenyatwa, Harare General, Avondale Clinic, Arundel Hospital, Nkayi District Hospital shown with phone numbers |
| Staff signup | Staff Login → Request Staff Account | Shows "pending approval" message |
| Login while pending | Try logging in immediately | Blocked with pending-approval message |
| Admin approval | Log in as `admin`/`admin123` → Admin Panel → Approve | Account moves to "approved" in All Accounts |
| Approved login | Log back in as the newly approved account | Succeeds, shows Clinician Dashboard |
| Role delegation | As admin, use "Change Role" between Doctor/Nurse | Table reflects new role immediately |
| Change password | Log in as any user → sidebar "Change Password" → enter current + new password | Success message shown; old password no longer works, new one does |
| Clinician Dashboard | Submit a few screenings, then view as doctor/nurse | Table + chart populate |

---

## 🧠 Design Decisions

**Why Random Forest instead of deep learning?**
Clinical datasets this size (768 rows for diabetes, 300 rows for heart
disease) aren't large enough to train deep learning safely. Random Forest
is the accurate, interpretable choice for this data scale.

**Why SHAP?**
It's the standard way to explain individual tree-based model predictions —
showing exactly which inputs pushed a risk score up or down, directly
addressing the "black box AI" concern in health-tech.

**Why rule-based scoring for Dengue/Malaria/Cholera/Rabies instead of ML?**
No reliable public symptom-level dataset exists for these diseases. Rather
than overstate accuracy with a fabricated ML model, this project uses a
transparent, WHO-informed weighted scoring system — transparency itself is
a form of explainability here.

**Why does Rabies ignore its own score sometimes?**
Rabies is a special case: once neurological symptoms appear, it is fatal in
essentially 100% of cases, but it is almost entirely preventable with
prompt post-exposure prophylaxis (PEP) after a bite or scratch — regardless
of how mild things look at first. Because of this, the app deliberately
**overrides** the weighted percentage to "High risk" and shows an urgent
message whenever a bite/scratch is reported, even if the calculated score
would otherwise read as Low or Moderate. This is a deliberate clinical
safety decision, not a bug — a screening tool must never let a low
percentage discourage someone with a genuine bite from seeking urgent care.

**Why local Zimbabwean hospital data instead of a live API?**
For a free-tier academic demo, verified static contact data is more
reliable than depending on a live location API that could fail mid-judging.
Numbers were verified via public directories as of July 2026 — a note in
`hospitals.json` flags that they should be reconfirmed for any real
deployment, since institutional contact numbers do change over time.

**Offline mode (roadmap):**
Planned approach: export trained `.pkl` models to a lightweight on-device
format (e.g. ONNX via `skl2onnx`), or run rule-based scoring directly on
device since it's simple weighted arithmetic. Submissions would queue
locally and sync to the Clinician Dashboard once connectivity returns.

---

## ⚠️ Disclaimer

This tool provides a **screening risk estimate only**. It is **not a medical
diagnosis**. It is designed to help people in low-access areas decide
whether to seek professional care sooner — it does not replace a doctor.

---

## 🙋 About

An academic project exploring applied data science and explainable AI for
early disease risk screening, localized for Zimbabwe with chiShona and
isiNdebele language support and real local health facility data.

**Author:** Paul Makarimayi
