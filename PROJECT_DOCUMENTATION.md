# Crop Yield Prediction Project Documentation

## 1) Project Goal
This project now trains a **pre-sowing yield model** for crop decision support.

It learns:
- **Inputs:** pre-sowing environment + crop/season
- **Output:** expected yield

So the model approximates: `f(environment_before_sowing, crop_type) -> yield`.

---

## 2) Files
- `yield_prediction_dataset.csv` — raw row-level observations (dates across 2023)
- `train_model.py` — preprocessing + training + reports + artifact save
- `app.py` — Streamlit inference app aligned to new feature schema
- `models/yield_prediction_pipeline.joblib` — saved trained artifact
- `models/reports/` — metrics, importances, plots, and cycle-level training data snapshot

---

## 3) New Preprocessing Pipeline (`train_model.py`)

### A) Raw cleaning
- Parses `date_of_image` with `dayfirst=True`
- Converts numeric columns safely (`errors='coerce'`)
- Normalizes `crop_type` to lowercase/trimmed
- Drops rows missing critical columns

### B) Cycle-level construction
Builds one row per `(field_id, crop_type)` group:
- Sorts by date
- Uses early fraction of rows as a **pre-window proxy**
- Aggregates pre-window features:
  - `avg_temp_pre`
  - `total_rainfall_pre`
  - `avg_soil_moisture_pre`
- Adds context columns:
  - `latitude`, `longitude`, `season`
  - optional `Area (metre sq)`
- Sets target `yield` as average of post-window yield values

### C) Modeling
- Numeric preprocessing: median imputation + standard scaling
- Categorical preprocessing: most-frequent imputation + one-hot encoding
- Regressor: `RandomForestRegressor(n_estimators=500, random_state=42)`
- Train/test split: `test_size=0.2`, `random_state=42`

### D) Reports and outputs
- Saves metrics, feature importance, and plots under `models/reports/`
- Saves built cycle-level dataset to:
  - `models/reports/cycle_level_training_data.csv`
- Saves model artifact with:
  - `pipeline`
  - `numeric_features`, `categorical_features`
  - `crop_options`, `season_options`

---

## 4) Inference App (`app.py`)

The Streamlit app collects features aligned with training:
- `latitude`, `longitude`
- `avg_temp_pre`, `total_rainfall_pre`, `avg_soil_moisture_pre`
- `season`, `crop_type`
- `Area (metre sq)` only if expected by artifact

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
- This dataset does not include explicit sowing/harvest labels; preprocessing uses a **pre-window proxy strategy**.
- For higher-fidelity recommendation systems, replace proxy windows with real crop calendars or true agronomic cycle boundaries.
