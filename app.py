from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/yield_prediction_pipeline.joblib")


@st.cache_resource
def load_model_artifact(model_path: Path):
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def build_feature_row(inputs: dict, expected_features: set[str]) -> pd.DataFrame:
    if expected_features:
        row_data = {feature: np.nan for feature in expected_features}
        row_data.update(inputs)
        return pd.DataFrame([row_data])

    return pd.DataFrame([inputs])


def main() -> None:
    st.set_page_config(page_title="Yield Predictor", layout="centered")
    st.title("Crop Yield Prediction (Pre-sowing)")
    st.write("Enter pre-sowing conditions to estimate expected yield for a crop.")

    artifact = load_model_artifact(MODEL_PATH)
    if artifact is None:
        st.warning("Model file not found. Run: `python train_model.py`")
        st.stop()

    pipeline = artifact["pipeline"]
    numeric_features = artifact.get("numeric_features", [])
    categorical_features = artifact.get("categorical_features", [])
    crop_options = artifact.get("crop_options", [])
    season_options = artifact.get("season_options", [])
    expected_features = set(numeric_features + categorical_features)

    col1, col2 = st.columns(2)
    with col1:
        latitude = st.number_input("Latitude", value=22.62, format="%.6f")
        avg_temp_pre = st.number_input("Avg Temperature (Pre-sowing)", value=25.0, format="%.6f")
        total_rainfall_pre = st.number_input("Total Rainfall (Pre-sowing)", value=50.0, min_value=0.0, format="%.6f")
        avg_soil_moisture_pre = st.number_input("Avg Soil Moisture (Pre-sowing)", value=30.0, format="%.6f")

        area_m2 = None
        if "Area (metre sq)" in expected_features:
            area_m2 = st.number_input("Area (metre sq)", value=1000.0, min_value=0.0, format="%.2f")

    with col2:
        longitude = st.number_input("Longitude", value=88.49, format="%.6f")
        if season_options:
            season = st.selectbox("Season", options=season_options, index=0)
        else:
            season = st.selectbox("Season", options=["kharif", "rabi", "zaid"], index=0)

        if crop_options:
            crop_type = st.selectbox("Crop Type", options=crop_options, index=0)
        else:
            crop_type = st.text_input("Crop Type", value="rice")

    if st.button("Predict Yield", type="primary"):
        model_input = {
            "latitude": latitude,
            "longitude": longitude,
            "avg_temp_pre": avg_temp_pre,
            "total_rainfall_pre": total_rainfall_pre,
            "avg_soil_moisture_pre": avg_soil_moisture_pre,
            "season": season,
            "crop_type": str(crop_type).strip().lower(),
        }

        if area_m2 is not None:
            model_input["Area (metre sq)"] = area_m2

        features = build_feature_row(model_input, expected_features)
        if expected_features:
            missing_features = expected_features.difference(set(features.columns))
            if missing_features:
                st.error(
                    "Model is missing required input columns: "
                    + ", ".join(sorted(missing_features))
                )
                st.stop()

        try:
            prediction = float(pipeline.predict(features)[0])
            st.success(f"Predicted Yield: {prediction:.2f} Metric tons")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
