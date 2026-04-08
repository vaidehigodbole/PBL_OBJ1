import streamlit as st
import numpy as np
import joblib
from lime.lime_tabular import LimeTabularExplainer
import google.generativeai as genai

# -------------------------------
# Gemini AI Setup
# -------------------------------
genai.configure(api_key="AIzaSyCJtvkdD6P6gcAGp2t8THUQ1ERMR9FxU88")
model_ai = genai.GenerativeModel("gemini-2.5-flash")

# -------------------------------
# Load Model Files
# -------------------------------
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_order = joblib.load("feature_order.pkl")

st.set_page_config(page_title="Enhanced Diabetes Risk & Prediction System", layout="wide")

# -------------------------------
# 🔥 UPDATED Prognosis Function ONLY
# -------------------------------
def generate_prognosis(prob, hba1c, fasting_glucose):

    if prob > 0.85 or hba1c >= 6.3:
        return "🚨 Very High Risk: Likely progression to diabetes within 1–2 months if no intervention is taken."

    elif prob > 0.7:
        return "⚠️ High Risk: Likely to develop diabetes within 2–4 months."

    elif prob > 0.5 or fasting_glucose >= 100:
        return "⚠️ Moderate Risk: Possible progression within 4–6 months."

    elif prob > 0.3:
        return "🟡 Mild Risk: Risk exists over 6–9 months."

    else:
        return "✅ Low Risk: Unlikely to develop diabetes in the near future."

# Sidebar
st.sidebar.title("🩺 Enhanced Diabetes App")
phase = st.sidebar.radio(
    "Select Phase",
    ["Phase 1: Basic Screening", "Phase 2: Blood Test & Prediction", "Phase 3: Lifestyle Plan"]
)

st.title("🩺 Enhanced Diabetes Risk & Prediction System")
st.caption("Three Phases: **Basic Screening → Blood Test → AI Lifestyle Plan**")

# ==========================================================
# 🏥 Phase 1
# ==========================================================
if "Phase 1" in phase:
    st.subheader("🏥 Phase 1 — Basic Screening")

    col1, col2 = st.columns(2)
    with col1:
        height = st.number_input("Height (cm)", 50.0, 250.0, 160.0)
    with col2:
        weight = st.number_input("Weight (kg)", 10.0, 250.0, 60.0)

    bmi = round(weight / ((height / 100) ** 2), 2)
    st.metric("Your BMI", bmi)

    if bmi < 18.5:
        st.info("Underweight — consider a nutrition consultation.")
    elif 18.5 <= bmi < 24.9:
        st.success("Normal weight — maintain a healthy lifestyle.")
    elif 25 <= bmi < 29.9:
        st.warning("Overweight — mild diabetes risk.")
    else:
        st.error("Obese — medical consultation recommended.")

    st.session_state["bmi"] = bmi
    st.session_state["age"] = st.number_input("Age", 1, 120, 35)
    st.session_state["gender"] = st.selectbox("Gender", ["Male", "Female"])

# ==========================================================
# 🧪 Phase 2
# ==========================================================
elif "Phase 2" in phase:
    st.subheader("🧪 Phase 2 — Blood Test Input & Prediction")

    col1, col2 = st.columns(2)
    with col1:
        urea = st.number_input("Urea", 0.0, 200.0, 30.0)
        creatinine = st.number_input("Creatinine", 0.0, 10.0, 1.0)
        cholesterol = st.number_input("Cholesterol", 50.0, 400.0, 180.0)
        triglycerides = st.number_input("Triglycerides", 20.0, 500.0, 150.0)
        hdl = st.number_input("HDL", 10.0, 100.0, 45.0)
    with col2:
        ldl = st.number_input("LDL", 10.0, 300.0, 110.0)
        vldl = st.number_input("VLDL", 5.0, 100.0, 25.0)
        fasting_glucose = st.number_input("Fasting Glucose", 50.0, 400.0, 95.0)
        post_glucose = st.number_input("Postprandial Glucose", 50.0, 500.0, 140.0)
        hba1c = st.number_input("HbA1c", 3.0, 15.0, 5.8)

    input_data = np.array([[urea, creatinine, cholesterol, triglycerides,
                            hdl, ldl, vldl, fasting_glucose,
                            post_glucose, hba1c]])

    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    st.markdown("### 🧾 Model Prediction")
    st.write(f"**Predicted Probability:** {probability * 100:.2f}%")
    st.write(f"**Class:** {'Diabetic' if prediction == 1 else 'Non-Diabetic'}")

    # Prognosis (UNCHANGED UI)
    st.markdown("### 🧠 Prognosis (Future Risk)")
    prognosis_msg = generate_prognosis(probability, hba1c, fasting_glucose)

    if "High Risk" in prognosis_msg:
        st.error(prognosis_msg)
    elif "Moderate Risk" in prognosis_msg:
        st.warning(prognosis_msg)
    else:
        st.success(prognosis_msg)

    # Clinical classification
    if hba1c >= 6.5 or fasting_glucose >= 126:
        st.error("🔴 Clinical: Diabetic")
    elif 5.7 <= hba1c < 6.5:
        st.warning("🟠 Clinical: Pre-Diabetic")
    else:
        st.success("🟢 Clinical: Normal")

    # LIME
    st.markdown("### 🔍 Explainability (LIME)")
    st.info("🔍 Your risk is influenced mainly by:")
    
    explainer = LimeTabularExplainer(
        training_data=np.zeros((1, len(feature_order))),
        feature_names=feature_order,
        mode="classification"
    )

    exp = explainer.explain_instance(scaled_input[0], model.predict_proba, num_features=6)
    for f in exp.as_list():
        st.write(f"• {f[0]}: {f[1]:.3f}")

# ==========================================================
# 🌿 Phase 3
# ==========================================================
elif "Phase 3" in phase:
    st.subheader("🌿 Lifestyle Plan")

    summary = f"Age: {st.session_state.get('age')}, BMI: {st.session_state.get('bmi')}"
    user_summary = st.text_area("Extra Notes")

    if st.button("Generate Plan"):
        prompt = f"""
        Create a daily lifestyle plan for:
        {summary}, {user_summary}
        Include diet, exercise, sleep.
        """
        response = model_ai.generate_content(prompt)
        st.success("Plan Generated")
        st.markdown(response.text)