import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
import shap

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "aqi_lstm_gru_model.h5"
SCALER_PATH = "scaler.pkl"

FEATURES = [
    'PM2.5','PM10','SO2','O3','NO2',
    'CO','temperature','humidity','wind_speed','traffic'
]

TIME_STEPS = 5

st.set_page_config(page_title="AQI Predictor", layout="wide")
st.title("🌍 AQI Prediction Dashboard")
st.subheader("Developed by CHANDRASEKARAN S & Team")
# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model_safe():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_model(MODEL_PATH)

model = load_model_safe()

if model is None:
    st.error("❌ Model file not found")
    st.stop()

# -------------------------------
# LOAD SCALER
# -------------------------------
def load_scaler():
    if os.path.exists(SCALER_PATH):
        return joblib.load(SCALER_PATH), True
    return MinMaxScaler(), False

scaler, scaler_loaded = load_scaler()

# -------------------------------
# HELPERS
# -------------------------------
def create_sequences(data):
    if len(data) <= TIME_STEPS:
        return np.empty((0, TIME_STEPS, data.shape[1]))
    return np.array([data[i:i+TIME_STEPS] for i in range(len(data)-TIME_STEPS)])

def ensure_scaler(df):
    global scaler, scaler_loaded
    if not scaler_loaded:
        scaler.fit(df[FEATURES])
        joblib.dump(scaler, SCALER_PATH)
        scaler_loaded = True

def aqi_rule(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    else:
        return "Bad"

# -------------------------------
# FILE UPLOAD
# -------------------------------
st.header("📁 Upload Dataset")

file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    try:
        df = pd.read_csv(file)

        st.subheader("📊 Data Preview")
        st.dataframe(df.head())

        # Validate features
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()

        ensure_scaler(df)

        # Scale features
        df_scaled = df.copy()
        df_scaled[FEATURES] = scaler.transform(df[FEATURES])

        # Create sequences
        X = create_sequences(df_scaled[FEATURES].values)

        if len(X) == 0:
            st.warning("⚠ Not enough data, using padding")
            padded = np.tile(df_scaled[FEATURES].values, (TIME_STEPS,1))[:TIME_STEPS]
            X = padded.reshape(1, TIME_STEPS, len(FEATURES))

        # -------------------------------
        # PREDICTION
        # -------------------------------
        preds_scaled = model.predict(X, verbose=0).flatten()

        # 🔥 Correct inverse scaling using dataset
        if "AQI" in df.columns:
            aqi_min = df["AQI"].min()
            aqi_max = df["AQI"].max()
        else:
            aqi_min, aqi_max = 0, 500  # fallback

        preds = preds_scaled * (aqi_max - aqi_min) + aqi_min

        # -------------------------------
        # ALIGNMENT FIX
        # -------------------------------
        df_result = df.iloc[TIME_STEPS:].copy()
        df_result = df_result.iloc[:len(preds)]
        preds = preds[:len(df_result)]

        df_result["Predicted_AQI"] = preds
        df_result["Category"] = df_result["Predicted_AQI"].apply(aqi_rule)

        # -------------------------------
        # RESULTS
        # -------------------------------
        st.subheader("📊 Results")

        for _, row in df_result.iterrows():
            st.write(f"AQI: {round(row['Predicted_AQI'],2)} → {row['Category']}")

        # -------------------------------
        # GRAPH
        # -------------------------------
        st.subheader("📈 AQI Trend")

        fig, ax = plt.subplots()
        ax.plot(df_result["Predicted_AQI"])
        ax.set_title("Predicted AQI Trend")
        st.pyplot(fig)

        # -------------------------------
        # METRICS
        # -------------------------------
        if "AQI" in df.columns:
            y_true = df["AQI"].iloc[TIME_STEPS:].iloc[:len(preds)]

            mae = mean_absolute_error(y_true, preds)
            rmse = np.sqrt(mean_squared_error(y_true, preds))
            r2 = r2_score(y_true, preds)

            st.subheader("📏 Evaluation Metrics")
            st.write(f"MAE: {mae:.2f}")
            st.write(f"RMSE: {rmse:.2f}")
            st.write(f"R² Score: {r2:.2f}")

        # -------------------------------
        # SHAP
        # -------------------------------
        st.subheader("🧠 SHAP Explainability")

        try:
            sample = X[:10]
            sample_flat = sample.reshape(sample.shape[0], -1)

            def model_wrapper(data):
                data = data.reshape(data.shape[0], TIME_STEPS, len(FEATURES))
                return model.predict(data)

            explainer = shap.KernelExplainer(model_wrapper, sample_flat)
            shap_values = explainer.shap_values(sample_flat)

            plt.figure()
            shap.summary_plot(shap_values, sample_flat, show=False)

            st.pyplot(plt.gcf())
            plt.clf()

        except Exception as e:
            st.warning(f"SHAP failed: {e}")

    except Exception as e:
        st.error(f"⚠ Error: {e}")

# -------------------------------
# MANUAL INPUT
# -------------------------------
st.header("🔢 Manual Prediction")

inputs = {}
cols = st.columns(2)

for i, f in enumerate(FEATURES):
    with cols[i % 2]:
        inputs[f] = st.number_input(f, 0.0, 500.0, 50.0)

if st.button("Predict AQI"):
    try:
        input_df = pd.DataFrame([inputs])
        ensure_scaler(input_df)

        scaled = scaler.transform(input_df[FEATURES])

        seq = np.tile(scaled, (TIME_STEPS,1)).reshape(1, TIME_STEPS, len(FEATURES))

        pred_scaled = model.predict(seq, verbose=0)[0][0]

        # 🔥 Same correct inverse scaling
        pred = pred_scaled * (aqi_max - aqi_min) + aqi_min

        category = aqi_rule(pred)

        st.success(f"🌟 Predicted AQI: {round(pred,2)} → {category}")

    except Exception as e:
        st.error(f"⚠ Prediction failed: {e}")
