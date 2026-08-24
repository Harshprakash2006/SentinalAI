import streamlit as st
import pandas as pd
import joblib


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="SentinelAI",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------
# Load trained model
# -----------------------------

model_package = joblib.load(
    "models/sentinel_real_model.pkl"
)

model = model_package["model"]
features = model_package["features"]


# -----------------------------
# Header
# -----------------------------

st.title("🛡️ SentinelAI")
st.subheader("AI-Powered Network Threat Detection")

st.write(
    "Upload network-flow data and SentinelAI will "
    "analyze it for potential PortScan activity."
)


# -----------------------------
# File uploader
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload Network CSV",
    type=["csv"]
)


if uploaded_file is not None:

    # Load uploaded data
    data = pd.read_csv(uploaded_file)

    # Clean column names
    data.columns = data.columns.str.strip()

    st.success(
        f"Loaded {len(data):,} network flows."
    )

    # -----------------------------
    # Check required features
    # -----------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in data.columns
    ]

    if missing_features:

        st.error(
            "The uploaded CSV is missing required "
            "network features."
        )

        st.write(
            "Missing features:",
            missing_features
        )

    else:

        # -----------------------------
        # Prepare input
        # -----------------------------

        X = data[features]

        X = X.replace(
            [float("inf"), float("-inf")],
            pd.NA
        )

        X = X.fillna(0)

        # -----------------------------
        # Make predictions
        # -----------------------------

        predictions = model.predict(X)

        probabilities = model.predict_proba(X)

        # Find attack probability
        attack_index = list(
            model.classes_
        ).index("attack")

        attack_confidence = (
            probabilities[:, attack_index]
        )

        # Store predictions
        data["Prediction"] = predictions

        data["Attack Probability"] = (
            attack_confidence
        )

        # -----------------------------
        # Statistics
        # -----------------------------

        total = len(data)

        attacks = (
            data["Prediction"] == "attack"
        ).sum()

        normal = (
            data["Prediction"] == "normal"
        ).sum()

        threat_percentage = (
            attacks / total
        ) * 100

        average_attack_probability = (
            data["Attack Probability"].mean()
        ) * 100

        # -----------------------------
        # Dashboard metrics
        # -----------------------------

        st.divider()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Flows",
            f"{total:,}"
        )

        col2.metric(
            "🟢 Normal",
            f"{normal:,}"
        )

        col3.metric(
            "🔴 Threats",
            f"{attacks:,}"
        )

        col4.metric(
            "Threat Rate",
            f"{threat_percentage:.2f}%"
        )

        # -----------------------------
        # Threat alert
        # -----------------------------

        st.divider()

        if attacks > 0:

            st.error(
                f"🚨 THREAT DETECTED — "
                f"{attacks:,} suspicious flows identified."
            )

        else:

            st.success(
                "✅ No suspicious activity detected."
            )

        # -----------------------------
        # AI confidence
        # -----------------------------

        st.subheader("🧠 AI Threat Analysis")

        st.metric(
            "Average Attack Probability",
            f"{average_attack_probability:.2f}%"
        )

        # -----------------------------
        # Prediction distribution
        # -----------------------------

        st.subheader("📊 Detection Summary")

        chart_data = (
            data["Prediction"]
            .value_counts()
        )

        st.bar_chart(chart_data)

        # -----------------------------
        # Most suspicious flows
        # -----------------------------

        st.subheader(
            "🚨 Most Suspicious Network Flows"
        )

        suspicious = data.sort_values(
            "Attack Probability",
            ascending=False
        )

        st.dataframe(
            suspicious[
                features[:8] +
                [
                    "Prediction",
                    "Attack Probability"
                ]
            ].head(20),
            use_container_width=True
        )

        # -----------------------------
        # Network flow analysis
        # -----------------------------

        st.subheader(
            "🔍 Network Flow Analysis"
        )
        st.dataframe(
            data[
                features[:8] +
                [
                    "Prediction",
                    "Attack Probability"
                ]
            ],
            use_container_width=True
        )