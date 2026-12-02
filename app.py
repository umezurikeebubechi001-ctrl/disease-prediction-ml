import joblib
import pandas as pd
import streamlit as st

# Page setup
st.set_page_config(
    page_title="Multi-Disease Prediction App", page_icon="🩺", layout="wide"
)


# Load all 3 saved model bundles once and cache them for speed
@st.cache_resource
def load_models():
    return {
        "Heart Disease": joblib.load("models/heart_model.joblib"),
        "Diabetes": joblib.load("models/diabetes_model.joblib"),
        "Breast Cancer": joblib.load("models/cancer_model.joblib"),
    }


models = load_models()


# Shared helper to run prediction and display risk bar cleanly
def show_result(bundle, input_df, disease_label):
    prediction = bundle["pipeline"].predict(input_df)[0]
    risk_prob = float(bundle["pipeline"].predict_proba(input_df)[0][1])

    st.subheader("Prediction Result")
    st.progress(risk_prob)

    if prediction == 1:
        st.error(
            f"**High Risk — {disease_label} Likely** (Estimated Probability: {risk_prob:.1%})"
        )
    else:
        st.success(
            f"**Low Risk — {disease_label} Unlikely** (Estimated Probability: {risk_prob:.1%})"
        )

    st.caption(
        f"Model used: **{bundle['model_name']}** | "
        f"Test ROC-AUC: **{bundle['metrics']['ROC-AUC']}** | "
        f"Test Recall: **{bundle['metrics']['Recall']}**"
    )


# --- Header ---
st.title("Multi-Disease Prediction System")
st.write(
    "Enter patient clinical measurements below to estimate the risk of "
    "**Heart Disease**, **Diabetes**, or **Breast Cancer** using tuned ML pipelines."
)
st.info(
    "Educational Disclaimer: This app is a machine learning portfolio project "
    "and is not a substitute for professional medical diagnosis."
)

tab1, tab2, tab3 = st.tabs(["Heart Disease", "Diabetes", "Breast Cancer"])

# ==========================================
# TAB 1: HEART DISEASE
# ==========================================
with tab1:
    bundle = models["Heart Disease"]
    st.subheader(f"Heart Disease Risk Assessment ({bundle['model_name']})")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=54)
        sex = st.selectbox("Sex", ["M", "F"])
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ASY", "ATA", "NAP", "TA"],
            help="ASY=Asymptomatic, ATA=Atypical Angina, NAP=Non-Anginal Pain, TA=Typical Angina",
        )
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=130
        )

    with col2:
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)", min_value=100, max_value=600, value=237
        )
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        )
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.number_input(
            "Max Heart Rate", min_value=60, max_value=220, value=138
        )

    with col3:
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
        oldpeak = st.number_input(
            "Oldpeak (ST Depression)",
            min_value=-3.0,
            max_value=7.0,
            value=0.6,
            step=0.1,
        )
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    if st.button("Predict Heart Disease", type="primary"):
        # Start with 0 for every column the trained pipeline expects
        row = {col: 0 for col in bundle["feature_names"]}
        row["Age"] = age
        row["RestingBP"] = resting_bp
        row["Cholesterol"] = cholesterol
        row["FastingBS"] = fasting_bs
        row["MaxHR"] = max_hr
        row["Oldpeak"] = oldpeak

        # Activate the matching one-hot encoded columns (same format as pd.get_dummies)
        for col_name in [
            f"Sex_{sex}",
            f"ChestPainType_{chest_pain}",
            f"RestingECG_{resting_ecg}",
            f"ExerciseAngina_{exercise_angina}",
            f"ST_Slope_{st_slope}",
        ]:
            if col_name in row:
                row[col_name] = 1

        input_df = pd.DataFrame([row])[bundle["feature_names"]]
        show_result(bundle, input_df, "Heart Disease")

# ==========================================
# TAB 2: DIABETES
# ==========================================
with tab2:
    bundle = models["Diabetes"]
    st.subheader(f"Diabetes Risk Assessment ({bundle['model_name']})")

    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
        glucose = st.number_input(
            "Glucose (mg/dL)", min_value=40, max_value=250, value=117
        )
        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)", min_value=30, max_value=140, value=72
        )
        skin_thickness = st.number_input(
            "Skin Thickness (mm)", min_value=5, max_value=100, value=29
        )

    with col2:
        insulin = st.number_input(
            "Insulin (mu U/mL)", min_value=10, max_value=900, value=125
        )
        bmi = st.number_input(
            "BMI", min_value=10.0, max_value=70.0, value=32.0, step=0.1
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.05,
            max_value=2.5,
            value=0.37,
            step=0.01,
        )
        age_d = st.number_input(
            "Age (years)", min_value=18, max_value=100, value=29, key="diabetes_age"
        )

    if st.button("Predict Diabetes", type="primary"):
        row = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age_d,
        }
        input_df = pd.DataFrame([row])[bundle["feature_names"]]
        show_result(bundle, input_df, "Diabetes")

# ==========================================
# TAB 3: BREAST CANCER
# ==========================================
with tab3:
    bundle = models["Breast Cancer"]
    st.subheader(f"Breast Cancer Biopsy Assessment ({bundle['model_name']})")
    st.write(
        "The 10 primary tumor mean measurements are shown below. "
        "The remaining 20 biopsy measurements are pre-filled with training medians inside the expandable section."
    )

    feature_names = bundle["feature_names"]
    defaults = bundle["default_values"]
    cancer_inputs = {}

    # Display first 10 features (mean measurements) in 2 clean columns
    cols = st.columns(2)
    for i, feat in enumerate(feature_names[:10]):
        cancer_inputs[feat] = cols[i % 2].number_input(
            feat.replace("_", " ").title(),
            value=round(float(defaults[feat]), 4),
            format="%.4f",
            key=f"cancer_{feat}",
        )

    # Tuck the other 20 features neatly into an expander so the form stays clean
    with st.expander("Advanced Biopsy Measurements (SE & Worst Values — Pre-filled)"):
        adv_cols = st.columns(2)
        for i, feat in enumerate(feature_names[10:]):
            cancer_inputs[feat] = adv_cols[i % 2].number_input(
                feat.replace("_", " ").title(),
                value=round(float(defaults[feat]), 4),
                format="%.4f",
                key=f"cancer_{feat}",
            )

    if st.button("Predict Breast Cancer", type="primary"):
        input_df = pd.DataFrame([cancer_inputs])[feature_names]
        show_result(bundle, input_df, "Malignant Tumor (Breast Cancer)")
