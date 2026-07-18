"""
Synthetic crop yield dataset generator for Cauvery delta talukas.

Generates ~50,000 rows of weekly field observations spanning 10 years
across 37 talukas in Thanjavur, Tiruvarur, Nagapattinam, and Mayiladuthurai.

Usage:
    python generate_dataset.py
    python generate_dataset.py --years 10 --output yield_prediction_dataset_large.csv
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

TALUK_DATA = [
    # Thanjavur district
    {"district": "THANJAVUR", "taluk": "KUMBAKONAM", "lat": 10.962, "lon": 79.378},
    {"district": "THANJAVUR", "taluk": "THANJAVUR", "lat": 10.787, "lon": 79.137},
    {"district": "THANJAVUR", "taluk": "PAPANASAM", "lat": 10.924, "lon": 79.275},
    {"district": "THANJAVUR", "taluk": "THIRUVAIYARU", "lat": 10.855, "lon": 79.198},
    {"district": "THANJAVUR", "taluk": "THIRUVIDAIMARUDUR", "lat": 10.046, "lon": 79.523},
    {"district": "THANJAVUR", "taluk": "THIRUVONAM", "lat": 10.748, "lon": 79.296},
    {"district": "THANJAVUR", "taluk": "BUDALUR", "lat": 10.079, "lon": 79.047},
    {"district": "THANJAVUR", "taluk": "ORATHANADU", "lat": 10.083, "lon": 79.331},
    {"district": "THANJAVUR", "taluk": "PATTUKKOTTAI", "lat": 10.424, "lon": 79.319},
    {"district": "THANJAVUR", "taluk": "PERAVURANI", "lat": 10.321, "lon": 79.251},
    # Tiruvarur district
    {"district": "TIRUVARUR", "taluk": "TIRUVARUR", "lat": 10.772, "lon": 79.636},
    {"district": "TIRUVARUR", "taluk": "MANNARGUDI", "lat": 10.665, "lon": 79.453},
    {"district": "TIRUVARUR", "taluk": "NEEDAMANGALAM", "lat": 10.768, "lon": 79.522},
    {"district": "TIRUVARUR", "taluk": "NANNILAM", "lat": 10.881, "lon": 79.451},
    {"district": "TIRUVARUR", "taluk": "THIRUTHURAIPPOONDI", "lat": 10.531, "lon": 79.515},
    {"district": "TIRUVARUR", "taluk": "VALANGAIMAN", "lat": 10.758, "lon": 79.378},
    {"district": "TIRUVARUR", "taluk": "KOOTHANALLUR", "lat": 10.721, "lon": 79.526},
    {"district": "TIRUVARUR", "taluk": "KODAVASAL", "lat": 10.798, "lon": 79.463},
    {"district": "TIRUVARUR", "taluk": "MUTHUPETTAI", "lat": 10.307, "lon": 79.479},
    # Nagapattinam district
    {"district": "NAGAPATTINAM", "taluk": "NAGAPATTINAM", "lat": 10.764, "lon": 79.844},
    {"district": "NAGAPATTINAM", "taluk": "VEDARANYAM", "lat": 10.357, "lon": 79.856},
    {"district": "NAGAPATTINAM", "taluk": "KILVELUR", "lat": 10.854, "lon": 79.738},
    {"district": "NAGAPATTINAM", "taluk": "THIRUKKUVALAI", "lat": 10.884, "lon": 79.649},
    # Mayiladuthurai district
    {"district": "MAYILADUTHURAI", "taluk": "MAYILADUTHURAI", "lat": 11.103, "lon": 79.653},
    {"district": "MAYILADUTHURAI", "taluk": "SIRKALI", "lat": 11.171, "lon": 79.738},
    {"district": "MAYILADUTHURAI", "taluk": "KUTHALAM", "lat": 11.165, "lon": 79.563},
    {"district": "MAYILADUTHURAI", "taluk": "THARANGAMBADI", "lat": 11.027, "lon": 79.851},
]

CROP_PROFILES = {
    "rice": {
        "base_yield_mean": 42.0,
        "base_yield_std": 5.0,
        "ndvi_base": 0.65,
        "ndvi_amplitude": 0.25,
        "gndvi_ratio": 0.82,
        "savi_L": 0.5,
        "optimal_rainfall_mm": 250.0,
        "optimal_temp_c": 28.0,
        "temp_tolerance": 6.0,
        "seasons": {
            "kuruvai": {"start_week": 25, "duration_weeks": 17},
            "samba": {"start_week": 40, "duration_weeks": 21},
            "thaladi": {"start_week": 6, "duration_weeks": 19},
        },
    },
    "sugarcane": {
        "base_yield_mean": 75.0,
        "base_yield_std": 8.0,
        "ndvi_base": 0.70,
        "ndvi_amplitude": 0.15,
        "gndvi_ratio": 0.80,
        "savi_L": 0.5,
        "optimal_rainfall_mm": 300.0,
        "optimal_temp_c": 30.0,
        "temp_tolerance": 5.0,
        "seasons": {
            "yearround": {"start_week": 1, "duration_weeks": 50},
        },
    },
    "sesame": {
        "base_yield_mean": 2.5,
        "base_yield_std": 0.6,
        "ndvi_base": 0.45,
        "ndvi_amplitude": 0.20,
        "gndvi_ratio": 0.78,
        "savi_L": 0.5,
        "optimal_rainfall_mm": 120.0,
        "optimal_temp_c": 32.0,
        "temp_tolerance": 5.0,
        "seasons": {
            "thaladi": {"start_week": 6, "duration_weeks": 15},
        },
    },
    "pulses": {
        "base_yield_mean": 1.8,
        "base_yield_std": 0.4,
        "ndvi_base": 0.42,
        "ndvi_amplitude": 0.18,
        "gndvi_ratio": 0.76,
        "savi_L": 0.5,
        "optimal_rainfall_mm": 100.0,
        "optimal_temp_c": 30.0,
        "temp_tolerance": 6.0,
        "seasons": {
            "thaladi": {"start_week": 7, "duration_weeks": 14},
        },
    },
    "ground nut": {
        "base_yield_mean": 3.0,
        "base_yield_std": 0.5,
        "ndvi_base": 0.48,
        "ndvi_amplitude": 0.22,
        "gndvi_ratio": 0.80,
        "savi_L": 0.5,
        "optimal_rainfall_mm": 150.0,
        "optimal_temp_c": 30.0,
        "temp_tolerance": 5.0,
        "seasons": {
            "thaladi": {"start_week": 6, "duration_weeks": 16},
        },
    },
    "cocunut": {
        "base_yield_mean": 1.2,
        "base_yield_std": 0.3,
        "ndvi_base": 0.58,
        "ndvi_amplitude": 0.08,
        "gndvi_ratio": 0.84,
        "savi_L": 0.5,
        "optimal_rainfall_mm": 180.0,
        "optimal_temp_c": 29.0,
        "temp_tolerance": 5.0,
        "seasons": {
            "yearround": {"start_week": 1, "duration_weeks": 52},
        },
    },
}

TALUK_SOIL_FACTORS = {}
RNG = np.random.default_rng(42)


def _init_taluk_soil_factors():
    for taluk_info in TALUK_DATA:
        key = taluk_info["taluk"]
        TALUK_SOIL_FACTORS[key] = RNG.normal(0.0, 0.08)


_init_taluk_soil_factors()


def get_week_of_year(date: pd.Timestamp) -> int:
    return int(date.isocalendar()[1])


def get_season_for_week(week: int) -> str:
    if 25 <= week <= 39:
        return "kuruvai"
    if week >= 40 or week <= 5:
        return "samba"
    return "thaladi"


def temperature_model(week_of_year: int, latitude: float, rng: np.random.Generator) -> float:
    day_of_year = int((week_of_year - 1) * 7 + 3)
    solar_angle = 2.0 * math.pi * (day_of_year - 80) / 365.25
    base_temp = 28.0 - 0.15 * (latitude - 10.0)
    seasonal = 3.5 * math.cos(solar_angle - math.pi)
    return base_temp + seasonal + rng.normal(0, 1.5)


def rainfall_model(week_of_year: int, rng: np.random.Generator) -> float:
    day_of_year = int((week_of_year - 1) * 7 + 3)
    solar_angle = 2.0 * math.pi * (day_of_year - 80) / 365.25
    ne_monsoon = 120.0 * max(0, math.cos(solar_angle - 3.0 * math.pi / 4))
    sw_monsoon = 60.0 * max(0, math.cos(solar_angle - math.pi / 2))
    baseline = 5.0
    weekly_mm = (baseline + ne_monsoon + sw_monsoon) / 4.3
    if rng.random() < 0.35:
        weekly_mm *= rng.uniform(1.5, 3.5)
    elif rng.random() < 0.15:
        weekly_mm *= 0.1
    return max(0.0, weekly_mm + rng.normal(0, weekly_mm * 0.3))


def soil_moisture_model(recent_rainfall: list[float], rng: np.random.Generator) -> float:
    decay = 0.7
    weighted = sum(r * (decay ** i) for i, r in enumerate(reversed(recent_rainfall)))
    normalized = min(100.0, weighted / 5.0)
    return max(0.0, normalized + rng.normal(0, 3.0))


def growth_curve(progress: float, crop: str) -> float:
    if crop == "cocunut":
        return 0.85 + 0.15 * math.sin(2.0 * math.pi * progress)
    if crop == "sugarcane":
        return 1.0 - 0.3 * (1.0 - progress) ** 2
    peak = 0.6
    if progress < peak:
        return 0.2 + 0.8 * (progress / peak) ** 0.8
    return 1.0 - 0.4 * ((progress - peak) / (1.0 - peak)) ** 1.5


def vegetation_indices(
    progress: float,
    rainfall_week: float,
    soil_moisture: float,
    profile: dict,
    rng: np.random.Generator,
) -> dict:
    gc = growth_curve(progress, "rice")
    ndvi = profile["ndvi_base"] + profile["ndvi_amplitude"] * gc
    ndvi += 0.05 * min(1.0, rainfall_week / 50.0)
    ndvi += rng.normal(0, 0.04)
    ndvi = max(0.10, min(0.92, ndvi))

    gndvi = ndvi * profile["gndvi_ratio"] + rng.normal(0, 0.03)
    gndvi = max(0.08, min(0.85, gndvi))

    moisture_signal = (soil_moisture / 100.0) * 0.4
    rain_signal = min(0.3, rainfall_week / 200.0)
    ndwi = -0.2 + moisture_signal + rain_signal + rng.normal(0, 0.05)
    ndwi = max(-0.50, min(0.50, ndwi))

    L = profile["savi_L"]
    savi_num = ndvi * (1 + L)
    savi_den = ndvi + L
    savi = savi_num / max(savi_den, 0.01) + rng.normal(0, 0.03)
    savi = max(0.10, min(0.85, savi))

    return {
        "NDVI": round(ndvi, 4),
        "GNDVI": round(gndvi, 4),
        "NDWI": round(ndwi, 4),
        "SAVI": round(savi, 4),
    }


def compute_yield(
    crop: str,
    rainfall_mm: float,
    temperature: float,
    ndvi: float,
    taluk: str,
    rng: np.random.Generator,
) -> float:
    profile = CROP_PROFILES[crop]
    base = profile["base_yield_mean"]
    soil_adj = TALUK_SOIL_FACTORS.get(taluk, 0.0)
    base_adj = base * (1.0 + soil_adj)

    rain_ratio = rainfall_mm / profile["optimal_rainfall_mm"]
    rainfall_effect = min(1.3, 0.3 + 0.7 * min(1.0, rain_ratio))

    temp_diff = abs(temperature - profile["optimal_temp_c"])
    temp_stress = max(0.2, 1.0 - max(0, temp_diff - profile["temp_tolerance"]) / 20.0)

    ndvi_norm = max(0.0, min(1.0, (ndvi - 0.1) / 0.7))
    ndvi_boost = 0.65 + 0.35 * ndvi_norm

    yield_val = base_adj * rainfall_effect * temp_stress * ndvi_boost
    yield_val += rng.normal(0, profile["base_yield_std"] * 0.3)
    return max(0.5, round(yield_val, 2))


def assign_active_crops(
    week: int, crop_types: list[str], rng: np.random.Generator
) -> list[tuple[str, str, int]]:
    assignments = []
    for crop in crop_types:
        profile = CROP_PROFILES[crop]
        for season_name, season_info in profile["seasons"].items():
            sw = season_info["start_week"]
            dur = season_info["duration_weeks"]
            ew = sw + dur
            cycle_len = 52

            for cycle_start in range(0, 10 * cycle_len, cycle_len):
                actual_sw = sw + cycle_start
                actual_ew = ew + cycle_start
                if actual_sw <= week < actual_ew:
                    progress = (week - actual_sw) / dur
                    assignments.append((crop, season_name, max(0, min(1, progress))))
                    break
    return assignments


def generate_dataset(years: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_year = 2024 - years
    crop_types = list(CROP_PROFILES.keys())
    taluk_coords = {t["taluk"]: (t["lat"], t["lon"]) for t in TALUK_DATA}
    taluk_districts = {t["taluk"]: t["district"] for t in TALUK_DATA}

    all_rows = []
    field_counter = 0

    for year in range(start_year, start_year + years):
        for week in range(1, 53):
            week_date = pd.Timestamp(f"{year}-01-01") + pd.Timedelta(weeks=week - 1, days=0)
            week_of_year = get_week_of_year(week_date)

            for taluk_info in TALUK_DATA:
                taluk = taluk_info["taluk"]
                lat = taluk_info["lat"] + rng.normal(0, 0.02)
                lon = taluk_info["lon"] + rng.normal(0, 0.02)

                active = assign_active_crops(week_of_year, crop_types, rng)
                if not active:
                    continue

                temp = temperature_model(week_of_year, taluk_info["lat"], rng)
                rainfall = rainfall_model(week_of_year, rng)

                recent_rain = [rainfall_model(week_of_year - i, rng) for i in range(1, 5)]
                sm = soil_moisture_model(recent_rain, rng)

                for crop, season, progress in active:
                    profile = CROP_PROFILES[crop]
                    indices = vegetation_indices(progress, rainfall, sm, profile, rng)
                    yield_val = compute_yield(crop, rainfall, temp, indices["NDVI"], taluk, rng)

                    area = round(rng.uniform(8000, 12000), 1)
                    field_id = f"{taluk_districts[taluk]}_{taluk}_{crop}_{year}_{week:02d}"

                    all_rows.append({
                        "field_id": field_id,
                        "date_of_image": week_date.strftime("%d-%m-%Y"),
                        "latitude": round(lat, 4),
                        "longitude": round(lon, 4),
                        "NDVI": indices["NDVI"],
                        "GNDVI": indices["GNDVI"],
                        "NDWI": indices["NDWI"],
                        "SAVI": indices["SAVI"],
                        "soil_moisture": round(sm, 2),
                        "temperature": round(temp, 2),
                        "rainfall": round(rainfall, 2),
                        "crop_type": crop,
                        "Area (metre sq)": area,
                        "yield": yield_val,
                    })
                    field_counter += 1

                if field_counter > 0 and field_counter % 10000 == 0:
                    print(f"  Generated {field_counter:,} rows so far...")

    df = pd.DataFrame(all_rows)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Cauvery delta crop yield dataset")
    parser.add_argument("--years", type=int, default=10, help="Number of years (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--output",
        type=str,
        default="yield_prediction_dataset_large.csv",
        help="Output CSV filename",
    )
    args = parser.parse_args()

    print(f"Generating {args.years}-year dataset for {len(TALUK_DATA)} talukas...")
    df = generate_dataset(args.years, args.seed)

    output_path = Path(args.output)
    df.to_csv(output_path, index=False)

    print(f"\nSaved: {output_path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nCrop distribution:")
    print(df["crop_type"].value_counts().to_string())
    print(f"\nYield statistics:")
    print(df["yield"].describe().to_string())
    print(f"\nDistrict distribution:")
    districts = [t["district"] for t in TALUK_DATA for _ in range(1)]
    dist_counts = df["field_id"].apply(lambda x: x.split("_")[0]).value_counts()
    print(dist_counts.to_string())
    print(f"\nDate range: {df['date_of_image'].min()} to {df['date_of_image'].max()}")


if __name__ == "__main__":
    main()
