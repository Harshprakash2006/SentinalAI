import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(
    page_title="SentinelAI",
    page_icon="🛡️"
)

st.title("🛡️ SentinelAI")
st.subheader("AI-Powered Critical Infrastructure Threat Detection")

# Load trained model
model = joblib.load("models/sentinel_model.pkl")

st.success("🟢 AI Detection Engine Online")

st.divider()

st.subheader("🔍 Network Activity Analysis")

# Input fields
packet_rate = st.number_input(
    "Packet Rate",
    min_value=0,
    value=100
)

packet_size = st.number_input(
    "Packet Size",
    min_value=0,
    value=500
)

failed_logins = st.number_input(
    "Failed Login Attempts",
    min_value=0,
    value=0
)

connection_count = st.number_input(
    "Connection Count",
    min_value=0,
    value=10
)

# Analyze
if st.button("🔎 Analyze Activity"):

    new_activity = pd.DataFrame([{
        "packet_rate": packet_rate,
        "packet_size": packet_size,
        "failed_logins": failed_logins,
        "connection_count": connection_count
    }])

    # Prediction
    prediction = model.predict(new_activity)[0]

    # Confidence
    probabilities = model.predict_proba(new_activity)[0]
    confidence = max(probabilities)

    st.divider()

    if prediction == "attack":

        st.error("🚨 THREAT DETECTED")

        st.write("**Risk Level:** HIGH")
        st.write(f"**Confidence:** {confidence * 100:.2f}%")

        st.subheader("⚠️ Threat Indicators")

        if packet_rate > 500:
            st.warning("High packet rate detected")

        if packet_size > 2000:
            st.warning("Unusually large packet size")

        if failed_logins > 10:
            st.warning("Multiple failed login attempts")

        if connection_count > 50:
            st.warning("High connection count")

    else:

        st.success("✅ NORMAL ACTIVITY")

        st.write("**Risk Level:** LOW")
        st.write(f"**Confidence:** {confidence * 100:.2f}%")