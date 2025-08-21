import streamlit as st
import pickle
import numpy as np

# Load the trained model
with open("sleep_model.pkl", "rb") as file:
    model = pickle.load(file)

# App title
st.set_page_config(page_title="Sleep Disorder Predictor", layout="centered")
st.title("🛏️ Sleep Disorder Prediction App")
st.markdown("Enter your health and lifestyle details to check the likelihood of a sleep disorder.")

# User inputs
bmi_category = st.selectbox("BMI Category", ['Normal', 'Overweight', 'Obese', 'Underweight'])
physical_activity = st.slider("Physical Activity Level (hours/week)", 0, 20, 5)
sleep_duration = st.slider("Average Sleep Duration (hours/day)", 0.0, 12.0, 7.0, step=0.5)

# Encode BMI Category to match LabelEncoder used in training
bmi_mapping = {'Normal': 2, 'Overweight': 3, 'Obese': 1, 'Underweight': 0}
bmi_encoded = bmi_mapping[bmi_category]

# Predict button
if st.button("Predict"):
    input_data = np.array([[bmi_encoded, physical_activity, sleep_duration]])
    prediction = model.predict(input_data)[0]

    # Decode prediction
    disorder_mapping = {0: "Insomnia", 1: "None", 2: "Sleep Apnea"}
    result = disorder_mapping.get(prediction, "Unknown")

    st.success(f"🩺 Predicted Sleep Condition: **{result}**")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Scikit-learn")
