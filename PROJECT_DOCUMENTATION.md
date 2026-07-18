# Crop Yield Prediction Project Documentation

## 1) Project Goal
This project trains a **yield prediction model** for crop decision support.

It learns:
- **Inputs:** observed field/environment features + crop/season
- **Output:** expected yield

So the model approximates: `f(field_features, crop_type) -> yield`.

---

## 2) Files
- `yield_prediction_dataset.csv` — source dataset used directly for training
- `train_model.py` — cleaning + training + reports + artifact save
- `app.py` — Streamlit inference app aligned to model feature metadata
- `models/yield_prediction_pipeline.joblib` — saved trained artifact
- `models/reports/` — metrics, importances, and plots

---

## 3) Training Pipeline (`train_model.py`)

### A) Raw cleaning
- Parses `date_of_image` with `dayfirst=True`
- Converts numeric columns safely (`errors='coerce'`)
- Normalizes `crop_type` to lowercase/trimmed
- Derives `season` from month (`kuruvai`/`samba`/`thaladi`)
- Adds assumed stage-aware features (`days_since_sowing`, `stage_progress`, `growth_stage`) from season calendar

At inference time in the app, `growth_stage` is computed automatically from `days_since_sowing`
and selected `season` using the same assumed season-duration logic.
- Drops rows missing critical columns

### B) Modeling
- Uses cleaned row-level dataset directly (no generated intermediate training dataset)
- Numeric preprocessing: median imputation + standard scaling
- Categorical preprocessing: most-frequent imputation + one-hot encoding
- Regressor: `RandomForestRegressor(n_estimators=500, random_state=42)`
- Train/test split: `test_size=0.2`, `random_state=42`

### C) Reports and outputs
- Saves metrics, feature importance, and plots under `models/reports/`
- Saves model artifact with:
  - `pipeline`
  - `numeric_features`, `categorical_features`, `input_features`
  - `crop_options`, `season_options`

---

## 4) Inference App (`app.py`)

The Streamlit app builds inputs from artifact metadata:
- Numeric fields expected by the trained model (for example: `latitude`, `longitude`, `NDVI`, `GNDVI`, `NDWI`, `SAVI`, `soil_moisture`, `temperature`, `rainfall`)
- Categorical fields expected by the trained model (typically `season`, `crop_type`)

The app loads expected feature names from artifact metadata and builds a prediction row accordingly.

---

## 5) Run Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train:
   ```bash
   python train_model.py
   ```
3. Run app:
   ```bash
   streamlit run app.py
   ```

---

## 6) Notes
- Training is based solely on `yield_prediction_dataset.csv`.
- No synthetic cycle-level or recommendation dataset is generated during training.
