# Crop Yield Prediction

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
- evaluation reports/plots in `models/reports/`

Training now uses `yield_prediction_dataset.csv` directly (row-level):
- Cleans date and numeric columns
- Adds Cauvery-delta `season` labels from `date_of_image` month (`kuruvai`/`samba`/`thaladi`)
- Adds stage-aware assumed features: `days_since_sowing`, `stage_progress`, `growth_stage`
- Trains yield model directly on observed sensor/index features + crop/season

In the app, `growth_stage` is auto-derived from `days_since_sowing` and selected `season`
(manual growth-stage input is not required).

## 3) Run frontend

```bash
streamlit run app.py
```

Then open the local URL shown in terminal and predict yield from:
- `latitude`, `longitude`
- vegetation/sensor features in the trained model (for example `NDVI`, `GNDVI`, `NDWI`, `SAVI`, `soil_moisture`, `temperature`, `rainfall`)
- `season`, `crop_type` (and `Area (metre sq)` if present in the dataset/model)

You can also click a location on the Cauvery-delta map in the app.
The app targets prediction for the **surrounding 1 hectare** at the clicked location.
It attempts to fetch:
- `NDVI`, `GNDVI`, `NDWI`, `SAVI` from Google Earth Engine (Sentinel-2, recent median composite)
- `temperature`, `rainfall` from NASA POWER (daily aggregation)
- `soil_moisture` from ISRIC SoilGrids (`wv0010`, 0–5 cm)
- Cropland masking/farmland coverage from ESA WorldCover (via Google Earth Engine)

If ISRIC SoilGrids is temporarily unavailable (for example HTTP 503), the app retries automatically
and falls back to NASA POWER `GWETTOP` for soil-moisture estimation.

The map displays a green cropland mask layer and reports cropland coverage (%) inside the selected 1-hectare buffer.

If any live values are unavailable, the app falls back to nearest available values from the local dataset.

For Google Earth Engine access, configure authentication before running the app (for example via service account):
- `EE_SERVICE_ACCOUNT`
- `GOOGLE_APPLICATION_CREDENTIALS` (path to service-account JSON key)
- `EE_PROJECT` (required), or enter the project ID in the app field `Earth Engine Project ID`

The app is preconfigured to use default Earth Engine project ID: `mlminiproject-486106`.
Set `EE_PROJECT` only if you want to override this default.

If the trained model does not include `Area (metre sq)` as an input feature, the app shows prediction in model target units
and assumes the historical `yield` target corresponds to **10 hectares**. It then rescales output to
a 1-hectare estimate (and also shows a cropland-coverage-adjusted value when available).
