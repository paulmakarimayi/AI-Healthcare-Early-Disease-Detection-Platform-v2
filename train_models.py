"""
RotaHack24 - AI Healthcare Early Disease Detection Platform
Trains Random Forest models for Diabetes and Heart Disease prediction.
Saves models + SHAP explainers for use in the Streamlit app.

Run once: python train_models.py
"""
import pandas as pd
import numpy as np
import joblib
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. DIABETES MODEL (Pima Indians Diabetes Dataset)
# ---------------------------------------------------------------------------
print("=" * 60)
print("Training Diabetes model...")
print("=" * 60)

diabetes_cols = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age", "outcome"
]
df_d = pd.read_csv("data/diabetes.csv", header=None, names=diabetes_cols)

X_d = df_d.drop("outcome", axis=1)
y_d = df_d["outcome"]

Xd_train, Xd_test, yd_train, yd_test = train_test_split(
    X_d, y_d, test_size=0.2, random_state=42, stratify=y_d
)

diabetes_model = RandomForestClassifier(
    n_estimators=200, max_depth=6, random_state=42, class_weight="balanced"
)
diabetes_model.fit(Xd_train, yd_train)

yd_pred = diabetes_model.predict(Xd_test)
print(f"Accuracy:  {accuracy_score(yd_test, yd_pred):.3f}")
print(f"Precision: {precision_score(yd_test, yd_pred):.3f}")
print(f"Recall:    {recall_score(yd_test, yd_pred):.3f}")
print(f"F1:        {f1_score(yd_test, yd_pred):.3f}")

joblib.dump(diabetes_model, "models/diabetes_model.pkl")
joblib.dump(list(X_d.columns), "models/diabetes_features.pkl")

diabetes_explainer = shap.TreeExplainer(diabetes_model)
joblib.dump(diabetes_explainer, "models/diabetes_explainer.pkl")

# ---------------------------------------------------------------------------
# 2. HEART DISEASE MODEL (UCI Heart Disease Dataset)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Training Heart Disease model...")
print("=" * 60)

df_h = pd.read_csv("data/heart.csv", encoding="utf-8-sig")
df_h.columns = [c.strip().lower() for c in df_h.columns]

X_h = df_h.drop("target", axis=1)
y_h = df_h["target"]

Xh_train, Xh_test, yh_train, yh_test = train_test_split(
    X_h, y_h, test_size=0.2, random_state=42, stratify=y_h
)

heart_model = RandomForestClassifier(
    n_estimators=200, max_depth=6, random_state=42, class_weight="balanced"
)
heart_model.fit(Xh_train, yh_train)

yh_pred = heart_model.predict(Xh_test)
print(f"Accuracy:  {accuracy_score(yh_test, yh_pred):.3f}")
print(f"Precision: {precision_score(yh_test, yh_pred):.3f}")
print(f"Recall:    {recall_score(yh_test, yh_pred):.3f}")
print(f"F1:        {f1_score(yh_test, yh_pred):.3f}")

joblib.dump(heart_model, "models/heart_model.pkl")
joblib.dump(list(X_h.columns), "models/heart_features.pkl")

heart_explainer = shap.TreeExplainer(heart_model)
joblib.dump(heart_explainer, "models/heart_explainer.pkl")

print("\nAll models and explainers saved to /models")
print("You can now run: streamlit run app.py")
