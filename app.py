import streamlit as st
import requests
import pandas as pd

API_URL = "https://lithium-ion-battery-health-prediction.onrender.com"

import requests

try:
    requests.get(
        "https://lithium-ion-battery-health-prediction.onrender.com",
        timeout=30
    )
except:
    pass


st.set_page_config(
    page_title="Battery Health Predictor",
)

st.title("Battery Health Prediction")

st.write(
    "Predict battery condition using the trained ML model."
)



cycle_number = st.number_input(
    "Cycle Number",
    min_value=1,
    value=50
)

mean_voltage = st.number_input(
    "Mean Voltage",
    value=3.47,
    format="%.4f"
)

voltage_std = st.number_input(
    "Voltage Standard Deviation",
    value=0.28,
    format="%.4f"
)

mean_current = st.number_input(
    "Mean Current",
    value=0.95,
    format="%.4f"
)

mean_temperature = st.number_input(
    "Mean Temperature",
    value=8.20,
    format="%.4f"
)



if st.button("Predict"):

    payload = {

        "cycle_number":
            int(cycle_number),

        "mean_voltage":
            float(mean_voltage),

        "voltage_std":
            float(voltage_std),

        "mean_current":
            float(mean_current),

        "mean_temperature":
            float(mean_temperature)
    }

    try:

        response = requests.post(
            f"{API_URL}/predict",
            json=payload
        )

        result = response.json()

        st.success(
            f"Prediction: "
            f"{result['prediction']}"
        )

        st.info(
            f"Confidence: "
            f"{result['confidence']:.2%}"
        )

        if "engineered_features" in result:

            st.subheader(
                "Engineered Features"
            )

            st.write(
                result[
                    "engineered_features"
                ]
            )

    except Exception as e:

        st.error(
            f"Error: {e}"
        )



st.subheader("Recent Predictions")

try:

    history = requests.get(
        f"{API_URL}/history"
    )

    history_data = history.json()

    if len(history_data) > 0:

        df = pd.DataFrame(
            history_data
        )

        st.dataframe(
            df,
            use_container_width=True
        )

    else:

        st.write(
            "No predictions yet."
        )

except Exception:

    st.warning(
        "Could not fetch history."
    )