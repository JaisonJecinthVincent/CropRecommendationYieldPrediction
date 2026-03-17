# Crop Yield Prediction (Pre-sowing Decision Model)

## 1) Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Train model

```bash
python train_model.py
```

This creates:
- `models/yield_prediction_pipeline.joblib`
- `models/reports/cycle_level_training_data.csv`
- evaluation reports/plots in `models/reports/`

Training now performs cycle-level preprocessing:
- Cleans date and numeric columns
- Builds one row per `field_id + crop_type` cycle
- Uses pre-window aggregates (`avg_temp_pre`, `total_rainfall_pre`, `avg_soil_moisture_pre`)
- Trains yield model on pre-sowing features + crop/season

## 3) Run frontend

```bash
streamlit run app.py
```

Then open the local URL shown in terminal and predict yield from:
- `latitude`, `longitude`
- `avg_temp_pre`, `total_rainfall_pre`, `avg_soil_moisture_pre`
- `season`, `crop_type` (and `Area (metre sq)` if required by trained artifact)
