from pathlib import Path
import importlib
import math
import os
import time
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import requests

import streamlit as st
import streamlit.components.v1 as components


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "yield_prediction_pipeline.joblib"
DATASET_PATH = BASE_DIR / "yield_prediction_dataset.csv"

CAUVERY_DELTA_BOUNDS = {
    "min_lat": 10.0,
    "max_lat": 11.8,
    "min_lon": 78.3,
    "max_lon": 80.6,
}
CAUVERY_DELTA_CENTER = [10.95, 79.35]
DEFAULT_SEASONS = ["kuruvai", "samba", "thaladi"]
ONE_HECTARE_M2 = 10_000.0
ONE_HECTARE_BUFFER_METERS = math.sqrt(ONE_HECTARE_M2 / math.pi)
LIVE_LOOKBACK_DAYS = 30
WEATHER_LOOKBACK_DAYS = 7
CROPLAND_CLASS_VALUE = 40
CROPLAND_LAYER_NAME = "Cropland mask (ESA WorldCover)"
RETRIABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
ISRIC_RETRY_ATTEMPTS = 3
DEFAULT_EE_PROJECT_ID = "mlminiproject-486106"
ASSUMED_TRAINING_YIELD_AREA_HECTARES = 10.0
LEGACY_TO_CAUVERY_SEASON_MAP = {
    "kharif": "kuruvai",
    "rabi": "samba",
    "zaid": "thaladi",
}
DEFAULT_GROWTH_STAGES = ["establishment", "vegetative", "reproductive", "maturity"]
SEASON_ASSUMED_DURATION_DAYS = {
    "kuruvai": 120,
    "samba": 150,
    "thaladi": 130,
}
DEFAULT_PROFILE_SCORE = 60.0
DISASTER_SCENARIOS_PATH = BASE_DIR / "disaster_scenarios.csv"
TN_ADMIN_SHAPEFILE_PATH = (
    BASE_DIR.parent
    / "File_785143_24f1f233b25443468a2c0c09beb1626a"
    / "33"
    / "TAMILNADU_SUBDISTRICT_BDY.shp"
)
TN_ADMIN_LAYER_NAME = "Cauvery delta subdistrict blocks (785143)"


@st.cache_resource
def load_model_artifact(model_path: Path, model_mtime: float | None):
    _ = model_mtime
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data
def load_reference_data(data_path: Path) -> pd.DataFrame | None:
    if not data_path.exists():
        return None

    data = pd.read_csv(data_path)
    if "Unnamed: 13" in data.columns and "Area (metre sq)" not in data.columns:
        data = data.rename(columns={"Unnamed: 13": "Area (metre sq)"})

    numeric_columns = [
        "latitude",
        "longitude",
        "NDVI",
        "GNDVI",
        "NDWI",
        "SAVI",
        "soil_moisture",
        "temperature",
        "rainfall",
        "Area (metre sq)",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    if "crop_type" in data.columns:
        data["crop_type"] = data["crop_type"].astype(str).str.strip().str.lower()

    if "season" not in data.columns and "date_of_image" in data.columns:
        parsed_dates = pd.to_datetime(data["date_of_image"], dayfirst=True, errors="coerce")
        data["season"] = parsed_dates.dt.month.apply(infer_season_from_month)
    elif "season" in data.columns:
        data["season"] = data["season"].apply(
            lambda value: normalize_season_label(value) if pd.notna(value) else value
        )

    return data


def infer_season_from_month(month: float) -> str | None:
    if pd.isna(month):
        return None
    month_number = int(month)
    if month_number in {6, 7, 8, 9}:
        return "kuruvai"
    if month_number in {10, 11, 12, 1}:
        return "samba"
    return "thaladi"


def normalize_season_label(value) -> str:
    normalized = str(value).strip().lower()
    return LEGACY_TO_CAUVERY_SEASON_MAP.get(normalized, normalized)


def normalize_season_options(options: list[str]) -> list[str]:
    normalized_unique: list[str] = []
    for option in options:
        normalized = normalize_season_label(option)
        if normalized and normalized not in normalized_unique:
            normalized_unique.append(normalized)

    preferred = [season for season in DEFAULT_SEASONS if season in normalized_unique]
    other = [season for season in normalized_unique if season not in preferred]
    return preferred + other


def infer_growth_stage_from_progress(stage_progress: float) -> str:
    if stage_progress < 0.20:
        return "establishment"
    if stage_progress < 0.50:
        return "vegetative"
    if stage_progress < 0.80:
        return "reproductive"
    return "maturity"


def infer_growth_stage_from_days(days_since_sowing: float, season: str) -> tuple[str, float]:
    season_key = normalize_season_label(season)
    duration_days = SEASON_ASSUMED_DURATION_DAYS.get(season_key, 130)
    normalized_days = max(0.0, float(days_since_sowing))
    stage_progress = min(1.0, max(0.0, normalized_days / float(duration_days)))
    growth_stage = infer_growth_stage_from_progress(stage_progress)
    return growth_stage, stage_progress


def widget_key(prefix: str, feature: str) -> str:
    normalized = "".join(character if character.isalnum() else "_" for character in feature.lower())
    return f"{prefix}_{normalized.strip('_')}"


def load_map_dependencies():
    try:
        folium_module = importlib.import_module("folium")
        streamlit_folium_module = importlib.import_module("streamlit_folium")
        st_folium_function = getattr(streamlit_folium_module, "st_folium", None)
        if st_folium_function is None:
            return None, None
        return folium_module, st_folium_function
    except Exception:
        return None, None


def render_map_fallback(map_view) -> None:
    map_html = map_view._repr_html_()
    components.html(map_html, height=430)


def render_interactive_map(st_folium_function, map_view):
    render_attempts = [
        {
            "height": 430,
            "width": 900,
            "returned_objects": ["last_clicked"],
            "key": "cauvery_delta_map_v1",
        },
        {
            "height": 430,
            "width": 900,
            "key": "cauvery_delta_map_v2",
        },
        {
            "height": 430,
            "use_container_width": True,
            "key": "cauvery_delta_map_v3",
        },
    ]

    for kwargs in render_attempts:
        try:
            map_output = st_folium_function(map_view, **kwargs)
            if isinstance(map_output, dict):
                return map_output, None
            return {}, "Interactive map returned an unexpected response"
        except TypeError:
            continue
        except Exception as exc:
            return {}, f"Interactive map failed: {exc}"

    return {}, "Interactive map compatibility issue. Falling back to static map view."


def append_unique_note(note_list: list[str], note: str | None) -> None:
    if not note:
        return
    if note not in note_list:
        note_list.append(note)


def _shape_bbox_intersects_cauvery(shape_bbox: tuple[float, float, float, float]) -> bool:
    min_lon, min_lat, max_lon, max_lat = shape_bbox
    return not (
        max_lon < CAUVERY_DELTA_BOUNDS["min_lon"]
        or min_lon > CAUVERY_DELTA_BOUNDS["max_lon"]
        or max_lat < CAUVERY_DELTA_BOUNDS["min_lat"]
        or min_lat > CAUVERY_DELTA_BOUNDS["max_lat"]
    )


def _first_existing_field(fields: list[str], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in fields:
            return candidate
    return None


def _shape_to_geojson_geometry(shape, transformer=None) -> tuple[dict | None, tuple[float, float, float, float] | None]:
    points = list(getattr(shape, "points", []) or [])
    if not points:
        return None, None

    parts = list(getattr(shape, "parts", []) or [0])
    part_starts = parts + [len(points)]
    rings: list[list[list[float]]] = []

    min_lon = float("inf")
    min_lat = float("inf")
    max_lon = float("-inf")
    max_lat = float("-inf")

    for index in range(len(part_starts) - 1):
        start = part_starts[index]
        end = part_starts[index + 1]
        ring_points = points[start:end]
        if len(ring_points) < 3:
            continue

        transformed_ring: list[list[float]] = []
        for lon_value, lat_value in ring_points:
            try:
                lon = float(lon_value)
                lat = float(lat_value)
                if transformer is not None:
                    lon, lat = transformer.transform(lon, lat)
            except Exception:
                continue

            min_lon = min(min_lon, lon)
            min_lat = min(min_lat, lat)
            max_lon = max(max_lon, lon)
            max_lat = max(max_lat, lat)
            transformed_ring.append([lon, lat])

        if len(transformed_ring) < 3:
            continue
        rings.append(transformed_ring)

    if not rings:
        return None, None

    geometry_bbox = (min_lon, min_lat, max_lon, max_lat)

    if len(rings) == 1:
        return (
            {
                "type": "Polygon",
                "coordinates": [rings[0]],
            },
            geometry_bbox,
        )

    return (
        {
            "type": "MultiPolygon",
            "coordinates": [[ring] for ring in rings],
        },
        geometry_bbox,
    )


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_cauvery_block_geojson(shapefile_path: str):
    shape_path = Path(shapefile_path)
    if not shape_path.exists():
        return None, f"Shapefile not found: {shape_path}", []

    try:
        shapefile_module = importlib.import_module("shapefile")
    except Exception:
        return (
            None,
            "Shapefile parser unavailable. Install `pyshp` to enable block layer.",
            [],
        )

    try:
        reader = shapefile_module.Reader(str(shape_path))
    except Exception as exc:
        return None, f"Could not read shapefile: {exc}", []

    transformer = None
    source_crs_name = ""
    reader_bbox = tuple(reader.bbox)
    is_projected = max(abs(value) for value in reader_bbox) > 180.0

    if is_projected:
        prj_path = shape_path.with_suffix(".prj")
        if not prj_path.exists():
            return (
                None,
                f"Projected shapefile requires PRJ file for coordinate conversion: {prj_path.name}",
                [],
            )

        try:
            pyproj_module = importlib.import_module("pyproj")
        except Exception:
            return (
                None,
                "Projected shapefile detected. Install `pyproj` to enable block layer conversion.",
                [],
            )

        try:
            prj_wkt = prj_path.read_text(encoding="utf-8", errors="ignore")
            source_crs = pyproj_module.CRS.from_wkt(prj_wkt)
            target_crs = pyproj_module.CRS.from_epsg(4326)
            transformer = pyproj_module.Transformer.from_crs(
                source_crs,
                target_crs,
                always_xy=True,
            )
            source_crs_name = source_crs.name or "projected CRS"
        except Exception as exc:
            return None, f"Coordinate conversion setup failed: {exc}", []

    fields = [field[0] for field in reader.fields[1:]]
    block_field = _first_existing_field(
        fields,
        ["SUB_DIST", "BLOCK", "BLOCK_NAME", "TAHSIL", "TEHSIL", "NAME"],
    )
    district_field = _first_existing_field(
        fields,
        ["DISTRICT", "DIST_NAME", "DISTRICT_N", "DISTRICTNA"],
    )
    block_code_field = _first_existing_field(fields, ["SUBDIS_LGD", "BLOCK_LGD", "BLOCK_CODE"])
    level_field = _first_existing_field(fields, ["SUBDIS_TYP", "ADMIN_LEVE", "LEVEL", "TYPE"])

    features: list[dict] = []
    block_names: set[str] = set()
    district_names: set[str] = set()

    for record, shape in zip(reader.iterRecords(), reader.shapes()):
        geometry, geometry_bbox = _shape_to_geojson_geometry(shape, transformer)
        if geometry is None:
            continue
        if geometry_bbox is None or not _shape_bbox_intersects_cauvery(geometry_bbox):
            continue

        record_data = dict(zip(fields, record))
        block_name = str(record_data.get(block_field, "")).strip() if block_field else ""
        district_name = str(record_data.get(district_field, "")).strip() if district_field else ""
        block_code = str(record_data.get(block_code_field, "")).strip() if block_code_field else ""
        admin_level = str(record_data.get(level_field, "")).strip() if level_field else ""

        features.append(
            {
                "type": "Feature",
                "properties": {
                    "block_name": block_name if block_name else "Unnamed block",
                    "district_name": district_name if district_name else "Unknown district",
                    "block_code": block_code if block_code else "NA",
                    "admin_level": admin_level if admin_level else "NA",
                },
                "geometry": geometry,
            }
        )

        if block_name:
            if district_name:
                block_names.add(f"{district_name} - {block_name}")
            else:
                block_names.add(block_name)
        if district_name:
            district_names.add(district_name)

    if not features:
        return None, "No administrative polygons intersecting Cauvery bounds", []

    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }
    status_parts = [
        f"Loaded {len(features)} polygons from {shape_path.name}",
        f"{len(block_names)} named blocks",
    ]
    if district_names:
        status_parts.append(f"{len(district_names)} districts")
    if source_crs_name:
        status_parts.append(f"converted from {source_crs_name}")

    status = ", ".join(status_parts) + "."
    return geojson, status, sorted(block_names)


@st.cache_resource
def initialize_earth_engine(project_id: str | None = None):
    try:
        ee_module = importlib.import_module("ee")
    except Exception:
        return None, "Google Earth Engine SDK not installed"

    try:
        service_account = os.getenv("EE_SERVICE_ACCOUNT")
        credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        ee_project = (project_id or os.getenv("EE_PROJECT") or "").strip()

        if not ee_project:
            return (
                None,
                "Google Earth Engine project not configured. "
                "Set EE_PROJECT env var or enter project ID in the app.",
            )

        if service_account and credentials_path and Path(credentials_path).exists():
            credentials = ee_module.ServiceAccountCredentials(service_account, credentials_path)
            ee_module.Initialize(credentials=credentials, project=ee_project)
        else:
            ee_module.Initialize(project=ee_project)

        return ee_module, "Google Earth Engine"
    except Exception as exc:
        return None, f"Google Earth Engine unavailable: {exc}"


def to_valid_float(value):
    try:
        if value is None:
            return None
        parsed = float(value)
        if np.isnan(parsed):
            return None
        return parsed
    except (TypeError, ValueError):
        return None


@st.cache_data(ttl=12 * 60 * 60, show_spinner=False)
def fetch_cropland_mask_tile_url(ee_project_id: str | None):
    ee_module, engine_status = initialize_earth_engine(ee_project_id)
    if ee_module is None:
        return None, engine_status

    try:
        cauvery_region = ee_module.Geometry.Rectangle(
            [
                CAUVERY_DELTA_BOUNDS["min_lon"],
                CAUVERY_DELTA_BOUNDS["min_lat"],
                CAUVERY_DELTA_BOUNDS["max_lon"],
                CAUVERY_DELTA_BOUNDS["max_lat"],
            ],
            geodesic=False,
        )

        world_cover = ee_module.Image("ESA/WorldCover/v200/2021").select("Map")
        cropland_mask = world_cover.eq(CROPLAND_CLASS_VALUE).selfMask().clip(cauvery_region)
        cropland_visual = cropland_mask.visualize(
            min=0,
            max=1,
            palette=["#00c853"],
        )

        map_info = cropland_visual.getMapId({})
        tile_url = map_info["tile_fetcher"].url_format
        return tile_url, "Cropland mask from ESA WorldCover 2021 via Google Earth Engine"
    except Exception as exc:
        return None, f"Cropland mask unavailable: {exc}"


@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_cropland_coverage_for_one_hectare(
    latitude: float,
    longitude: float,
    ee_project_id: str | None,
):
    ee_module, engine_status = initialize_earth_engine(ee_project_id)
    if ee_module is None:
        return None, engine_status

    try:
        region = ee_module.Geometry.Point([longitude, latitude]).buffer(ONE_HECTARE_BUFFER_METERS)
        world_cover = ee_module.Image("ESA/WorldCover/v200/2021").select("Map")
        cropland_mask = world_cover.eq(CROPLAND_CLASS_VALUE)

        pixel_area = ee_module.Image.pixelArea().rename("area")

        total_area_stats = pixel_area.reduceRegion(
            reducer=ee_module.Reducer.sum(),
            geometry=region,
            scale=10,
            maxPixels=1_000_000_000,
            bestEffort=True,
        ).getInfo()

        cropland_area_stats = pixel_area.updateMask(cropland_mask).reduceRegion(
            reducer=ee_module.Reducer.sum(),
            geometry=region,
            scale=10,
            maxPixels=1_000_000_000,
            bestEffort=True,
        ).getInfo()

        total_area = to_valid_float((total_area_stats or {}).get("area"))
        cropland_area = to_valid_float((cropland_area_stats or {}).get("area"))

        if total_area is None or total_area <= 0:
            return None, "Could not compute total area for selected 1-hectare region"

        cropland_area = cropland_area or 0.0
        coverage_percent = (cropland_area / total_area) * 100.0
        coverage_percent = max(0.0, min(100.0, coverage_percent))
        return coverage_percent, "Cropland coverage from ESA WorldCover 2021"
    except Exception as exc:
        return None, f"Cropland coverage request failed: {exc}"


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def fetch_gee_indices_for_one_hectare(
    latitude: float,
    longitude: float,
    lookback_days: int,
    ee_project_id: str | None,
):
    ee_module, engine_status = initialize_earth_engine(ee_project_id)
    if ee_module is None:
        return None, engine_status

    region = ee_module.Geometry.Point([longitude, latitude]).buffer(ONE_HECTARE_BUFFER_METERS)
    end_day = date.today()
    start_day = end_day - timedelta(days=lookback_days)

    def add_indices(image):
        ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
        gndvi = image.normalizedDifference(["B8", "B3"]).rename("GNDVI")
        ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")
        savi = (
            image.expression(
                "1.5 * ((nir - red) / (nir + red + 0.5))",
                {
                    "nir": image.select("B8"),
                    "red": image.select("B4"),
                },
            )
            .rename("SAVI")
        )
        return image.addBands([ndvi, gndvi, ndwi, savi])

    try:
        collection = (
            ee_module.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(region)
            .filterDate(start_day.isoformat(), end_day.isoformat())
            .filter(ee_module.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
            .map(add_indices)
        )

        scene_count = int(collection.size().getInfo())
        if scene_count == 0:
            return None, "No recent Sentinel-2 scenes for this location"

        composite = collection.median()
        stats = (
            composite.select(["NDVI", "GNDVI", "NDWI", "SAVI"])
            .reduceRegion(
                reducer=ee_module.Reducer.mean(),
                geometry=region,
                scale=10,
                maxPixels=1_000_000_000,
                bestEffort=True,
            )
            .getInfo()
        )

        if not isinstance(stats, dict):
            return None, "Could not derive vegetation indices from Earth Engine"

        indices = {}
        for feature in ["NDVI", "GNDVI", "NDWI", "SAVI"]:
            parsed_value = to_valid_float(stats.get(feature))
            if parsed_value is not None:
                indices[feature] = parsed_value

        if not indices:
            return None, "Earth Engine did not return valid index values"

        return indices, f"Sentinel-2 median ({scene_count} scenes in last {lookback_days} days)"
    except Exception as exc:
        return None, f"Earth Engine request failed: {exc}"


@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_temperature_rainfall_from_nasa_power(
    latitude: float,
    longitude: float,
    past_days: int,
):
    request_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    end_day = date.today() - timedelta(days=1)
    start_day = end_day - timedelta(days=max(1, past_days - 1))

    params = {
        "parameters": "T2M,PRECTOTCORR,GWETTOP",
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": start_day.strftime("%Y%m%d"),
        "end": end_day.strftime("%Y%m%d"),
        "format": "JSON",
    }

    try:
        response = requests.get(request_url, params=params, timeout=25)
        response.raise_for_status()
        payload = response.json()

        parameter_data = payload.get("properties", {}).get("parameter", {})
        t2m_raw = parameter_data.get("T2M", {})
        rain_raw = parameter_data.get("PRECTOTCORR", {})
        gwettop_raw = parameter_data.get("GWETTOP", {})

        if not isinstance(t2m_raw, dict) or not isinstance(rain_raw, dict):
            return None, "NASA POWER did not return expected daily parameter structure"

        t2m_series = pd.to_numeric(pd.Series(list(t2m_raw.values())), errors="coerce")
        rain_series = pd.to_numeric(pd.Series(list(rain_raw.values())), errors="coerce")
        gwettop_series = (
            pd.to_numeric(pd.Series(list(gwettop_raw.values())), errors="coerce")
            if isinstance(gwettop_raw, dict)
            else pd.Series(dtype=float)
        )

        t2m_series = t2m_series[t2m_series > -900]
        rain_series = rain_series[rain_series > -900]
        gwettop_series = gwettop_series[gwettop_series > -900]

        weather = {}
        if not t2m_series.dropna().empty:
            weather["temperature"] = float(t2m_series.mean())

        if not rain_series.dropna().empty:
            weather["rainfall"] = float(rain_series.sum())

        if not gwettop_series.dropna().empty:
            gwet_mean = float(gwettop_series.mean())
            if gwet_mean <= 1.5:
                weather["soil_moisture"] = max(0.0, min(100.0, gwet_mean * 100.0))
            else:
                weather["soil_moisture"] = max(0.0, min(100.0, gwet_mean))

        if not weather:
            return None, "NASA POWER returned empty temperature/rainfall values"

        return (
            weather,
            f"NASA POWER daily aggregation ({past_days} days ending {end_day.isoformat()})",
        )
    except Exception as exc:
        return None, f"NASA POWER request failed: {exc}"


@st.cache_data(ttl=15 * 60, show_spinner=False)
def fetch_soil_moisture_from_isric(latitude: float, longitude: float):
    request_url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = {
        "lon": longitude,
        "lat": latitude,
        "property": "wv0010",
        "depth": "0-5cm",
        "value": "mean",
    }

    last_status_code = None

    for attempt in range(ISRIC_RETRY_ATTEMPTS):
        try:
            response = requests.get(request_url, params=params, timeout=25)
            status_code = response.status_code

            if status_code in RETRIABLE_HTTP_STATUSES and attempt < ISRIC_RETRY_ATTEMPTS - 1:
                time.sleep(1.2 * (attempt + 1))
                continue

            response.raise_for_status()
            payload = response.json()

            layers = payload.get("properties", {}).get("layers", [])
            if not isinstance(layers, list) or not layers:
                return None, "ISRIC SoilGrids did not return layer data"

            raw_moisture = None
            for layer in layers:
                name = str(layer.get("name", "")).lower()
                if "wv0010" not in name:
                    continue

                for depth_item in layer.get("depths", []):
                    depth_label = str(depth_item.get("label", "")).lower()
                    if depth_label and depth_label != "0-5cm":
                        continue

                    values = depth_item.get("values", {})
                    raw_moisture = to_valid_float(values.get("mean"))
                    if raw_moisture is not None:
                        break
                if raw_moisture is not None:
                    break

            if raw_moisture is None:
                return None, "ISRIC SoilGrids returned no usable soil moisture value"

            if raw_moisture <= 1.0:
                soil_moisture_percent = raw_moisture * 100.0
            elif raw_moisture > 100.0:
                soil_moisture_percent = raw_moisture / 10.0
            else:
                soil_moisture_percent = raw_moisture

            soil_moisture_percent = max(0.0, min(100.0, soil_moisture_percent))

            return (
                {"soil_moisture": float(soil_moisture_percent)},
                "ISRIC SoilGrids wv0010 (0-5cm)",
            )
        except requests.RequestException as exc:
            status_code = getattr(exc.response, "status_code", None)
            if status_code is not None:
                last_status_code = status_code

            if (
                status_code in RETRIABLE_HTTP_STATUSES
                and attempt < ISRIC_RETRY_ATTEMPTS - 1
            ):
                time.sleep(1.2 * (attempt + 1))
                continue

            if last_status_code in RETRIABLE_HTTP_STATUSES:
                return (
                    None,
                    f"ISRIC SoilGrids temporarily unavailable (HTTP {last_status_code})",
                )

            if status_code is not None:
                return None, f"ISRIC SoilGrids request failed (HTTP {status_code})"
            return None, f"ISRIC SoilGrids request failed: {exc}"
        except Exception as exc:
            return None, f"ISRIC SoilGrids parse error: {exc}"

    if last_status_code in RETRIABLE_HTTP_STATUSES:
        return None, f"ISRIC SoilGrids temporarily unavailable (HTTP {last_status_code})"
    return None, "ISRIC SoilGrids temporarily unavailable"


def is_in_cauvery_delta(latitude: float, longitude: float) -> bool:
    return (
        CAUVERY_DELTA_BOUNDS["min_lat"] <= latitude <= CAUVERY_DELTA_BOUNDS["max_lat"]
        and CAUVERY_DELTA_BOUNDS["min_lon"] <= longitude <= CAUVERY_DELTA_BOUNDS["max_lon"]
    )


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
    )
    c = 2 * math.asin(math.sqrt(a))
    return earth_radius_km * c


def get_nearest_record(reference_data: pd.DataFrame | None, latitude: float, longitude: float):
    if reference_data is None:
        return None
    if "latitude" not in reference_data.columns or "longitude" not in reference_data.columns:
        return None

    valid_rows = reference_data[["latitude", "longitude"]].notna().all(axis=1)
    if not valid_rows.any():
        return None

    candidates = reference_data.loc[valid_rows]
    distance_proxy = np.sqrt(
        (candidates["latitude"].astype(float) - latitude) ** 2
        + (candidates["longitude"].astype(float) - longitude) ** 2
    )
    nearest_index = distance_proxy.idxmin()
    nearest_record = candidates.loc[nearest_index]
    nearest_distance_km = haversine_distance_km(
        latitude,
        longitude,
        float(nearest_record["latitude"]),
        float(nearest_record["longitude"]),
    )
    return nearest_record, nearest_distance_km


def initialize_widget_state(
    numeric_features: list[str],
    categorical_features: list[str],
    numeric_defaults: dict[str, float],
    crop_options: list[str],
    season_options: list[str],
    stage_options: list[str],
) -> None:
    for feature in numeric_features:
        key = widget_key("num", feature)
        if key not in st.session_state:
            st.session_state[key] = float(numeric_defaults.get(feature, 0.0))

    for feature in categorical_features:
        key = widget_key("cat", feature)
        if key in st.session_state:
            continue

        if feature == "crop_type":
            st.session_state[key] = crop_options[0] if crop_options else "rice"
            continue

        if feature == "season":
            available_seasons = season_options or DEFAULT_SEASONS
            st.session_state[key] = available_seasons[0]
            continue

        if feature == "growth_stage":
            st.session_state[key] = ""
            continue

        st.session_state[key] = ""


def apply_numeric_updates_to_state(numeric_updates: dict[str, float], numeric_features: list[str]) -> None:
    for feature, value in numeric_updates.items():
        if feature not in numeric_features:
            continue
        st.session_state[widget_key("num", feature)] = float(value)


def apply_categorical_values_from_record(
    record: pd.Series,
    categorical_features: list[str],
    crop_options: list[str],
    season_options: list[str],
    stage_options: list[str],
) -> None:
    for feature in categorical_features:
        if feature not in record.index or pd.isna(record[feature]):
            continue

        value = str(record[feature]).strip().lower()
        key = widget_key("cat", feature)

        if feature == "crop_type" and crop_options:
            if value in crop_options:
                st.session_state[key] = value
            continue

        if feature == "season":
            value = normalize_season_label(value)
            available_seasons = season_options or DEFAULT_SEASONS
            if value in available_seasons:
                st.session_state[key] = value
            continue

        if feature == "growth_stage":
            st.session_state[key] = value
            continue

        st.session_state[key] = value


def gather_one_hectare_features(
    latitude: float,
    longitude: float,
    numeric_features: list[str],
    reference_data: pd.DataFrame | None,
    ee_project_id: str | None,
):
    required_numeric = {
        "NDVI",
        "GNDVI",
        "NDWI",
        "SAVI",
        "soil_moisture",
        "temperature",
        "rainfall",
    }

    numeric_updates: dict[str, float] = {}
    source_notes: list[str] = []
    issue_notes: list[str] = []
    cropland_coverage_percent = None
    filled_by_fallback: list[str] = []

    indices, index_source = fetch_gee_indices_for_one_hectare(
        latitude,
        longitude,
        LIVE_LOOKBACK_DAYS,
        ee_project_id,
    )
    if indices is not None:
        for feature in ["NDVI", "GNDVI", "NDWI", "SAVI"]:
            if feature in numeric_features and feature in indices:
                numeric_updates[feature] = float(indices[feature])
        append_unique_note(source_notes, f"Indices: {index_source} via Google Earth Engine")
    else:
        append_unique_note(issue_notes, index_source)

    nasa_weather, nasa_source = fetch_temperature_rainfall_from_nasa_power(
        latitude,
        longitude,
        WEATHER_LOOKBACK_DAYS,
    )
    if nasa_weather is not None:
        for feature in ["temperature", "rainfall"]:
            if feature in numeric_features and feature in nasa_weather:
                numeric_updates[feature] = float(nasa_weather[feature])
        append_unique_note(source_notes, f"Weather: {nasa_source}")
    else:
        append_unique_note(issue_notes, nasa_source)

    isric_soil, isric_source = fetch_soil_moisture_from_isric(
        latitude,
        longitude,
    )
    if isric_soil is not None:
        if "soil_moisture" in numeric_features and "soil_moisture" in isric_soil:
            numeric_updates["soil_moisture"] = float(isric_soil["soil_moisture"])
        append_unique_note(source_notes, f"Soil moisture: {isric_source}")
    else:
        if nasa_weather is not None and "soil_moisture" in nasa_weather:
            if "soil_moisture" in numeric_features:
                numeric_updates["soil_moisture"] = float(nasa_weather["soil_moisture"])
            append_unique_note(
                source_notes,
                "Soil moisture: NASA POWER GWETTOP fallback",
            )
            if isric_source and "temporarily unavailable" not in isric_source.lower():
                append_unique_note(issue_notes, isric_source)
        else:
            append_unique_note(issue_notes, isric_source)

    cropland_coverage_percent, cropland_source = fetch_cropland_coverage_for_one_hectare(
        latitude,
        longitude,
        ee_project_id,
    )
    if cropland_coverage_percent is not None:
        append_unique_note(
            source_notes,
            f"Cropland coverage in 1 hectare: {cropland_coverage_percent:.1f}% ({cropland_source})"
        )
    else:
        append_unique_note(issue_notes, cropland_source)

    nearest_record = None
    nearest_distance_km = None
    nearest_result = get_nearest_record(reference_data, latitude, longitude)
    if nearest_result is not None:
        nearest_record, nearest_distance_km = nearest_result
        missing_features = [
            feature
            for feature in required_numeric
            if feature in numeric_features and feature not in numeric_updates
        ]

        for feature in missing_features:
            if feature in nearest_record.index and pd.notna(nearest_record[feature]):
                try:
                    numeric_updates[feature] = float(nearest_record[feature])
                    filled_by_fallback.append(feature)
                except (TypeError, ValueError):
                    continue

        if filled_by_fallback and nearest_distance_km is not None:
            append_unique_note(
                source_notes,
                "Fallback for missing values: nearest dataset point "
                f"(~{nearest_distance_km:.1f} km)"
            )

    if "Area (metre sq)" in numeric_features:
        numeric_updates["Area (metre sq)"] = ONE_HECTARE_M2

    diagnostics = {
        "earth_engine_project_id": ee_project_id or "",
        "indices_source": index_source,
        "indices_values": indices or {},
        "nasa_power_source": nasa_source,
        "nasa_power_values": nasa_weather or {},
        "isric_source": isric_source,
        "isric_values": isric_soil or {},
        "soil_moisture_source": (
            "ISRIC SoilGrids"
            if isric_soil is not None
            else (
                "NASA POWER GWETTOP fallback"
                if nasa_weather is not None and "soil_moisture" in nasa_weather
                else "Unavailable"
            )
        ),
        "cropland_source": cropland_source,
        "cropland_coverage_percent": cropland_coverage_percent,
        "fallback_distance_km": nearest_distance_km,
        "fallback_features": filled_by_fallback,
        "source_notes": source_notes.copy(),
        "issue_notes": issue_notes.copy(),
    }

    return (
        numeric_updates,
        source_notes,
        issue_notes,
        nearest_record,
        cropland_coverage_percent,
        diagnostics,
    )


def build_feature_row(inputs: dict, expected_features: set[str]) -> pd.DataFrame:
    if expected_features:
        row_data = {feature: np.nan for feature in expected_features}
        row_data.update(inputs)
        return pd.DataFrame([row_data])

    return pd.DataFrame([inputs])


def to_per_hectare_yield(raw_prediction: float, uses_area_feature: bool) -> float:
    if uses_area_feature:
        return float(raw_prediction)
    return float(raw_prediction) / ASSUMED_TRAINING_YIELD_AREA_HECTARES


def build_crop_recommendation_table(
    pipeline,
    model_input: dict[str, float | str],
    crop_options: list[str],
    expected_features: set[str],
    uses_area_feature: bool,
) -> pd.DataFrame:
    recommendation_rows: list[dict[str, float | str]] = []

    for crop_name in crop_options:
        scenario_input = model_input.copy()
        scenario_input["crop_type"] = str(crop_name).strip().lower()

        scenario_features = build_feature_row(scenario_input, expected_features)
        raw_prediction = float(pipeline.predict(scenario_features)[0])
        per_hectare_prediction = to_per_hectare_yield(raw_prediction, uses_area_feature)

        recommendation_rows.append(
            {
                "crop_type": scenario_input["crop_type"],
                "predicted_yield_mt_per_hectare": per_hectare_prediction,
                "raw_model_output_mt": raw_prediction,
            }
        )

    recommendations_df = pd.DataFrame(recommendation_rows)
    recommendations_df = recommendations_df.sort_values(
        by="predicted_yield_mt_per_hectare",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)
    recommendations_df["rank"] = np.arange(1, len(recommendations_df) + 1)

    ordered_columns = [
        "rank",
        "crop_type",
        "predicted_yield_mt_per_hectare",
        "raw_model_output_mt",
    ]
    return recommendations_df[ordered_columns]


@st.cache_data(show_spinner=False)
def load_numeric_feature_profiles(data_path: Path, numeric_features: tuple[str, ...]):
    if not data_path.exists():
        return {}

    dataset = pd.read_csv(data_path)
    if "Unnamed: 13" in dataset.columns and "Area (metre sq)" not in dataset.columns:
        dataset = dataset.rename(columns={"Unnamed: 13": "Area (metre sq)"})

    feature_profiles: dict[str, dict[str, float]] = {}
    for feature in numeric_features:
        if feature not in dataset.columns:
            continue

        series = pd.to_numeric(dataset[feature], errors="coerce").dropna()
        if series.empty:
            continue

        feature_profiles[feature] = {
            "min": float(series.min()),
            "p05": float(series.quantile(0.05)),
            "p95": float(series.quantile(0.95)),
            "max": float(series.max()),
        }

    if "yield" in dataset.columns:
        yield_series = pd.to_numeric(dataset["yield"], errors="coerce").dropna()
        if not yield_series.empty:
            feature_profiles["yield"] = {
                "min": float(yield_series.min()),
                "p05": float(yield_series.quantile(0.05)),
                "p95": float(yield_series.quantile(0.95)),
                "max": float(yield_series.max()),
            }

    return feature_profiles


def evaluate_numeric_value(
    feature_name: str,
    value: float | None,
    profile: dict[str, float] | None,
) -> tuple[str, float, str]:
    if value is None:
        return "Missing", 0.0, f"{feature_name} is missing"

    if not profile:
        return (
            "Unprofiled",
            DEFAULT_PROFILE_SCORE,
            "Training distribution unavailable for this feature",
        )

    minimum = profile["min"]
    p05 = profile["p05"]
    p95 = profile["p95"]
    maximum = profile["max"]

    if p05 <= value <= p95:
        return "In-range", 100.0, "Within core training band (p05-p95)"

    if minimum <= value <= maximum:
        return (
            "Borderline",
            70.0,
            "Inside observed training range but outside core band",
        )

    distance = abs(value - minimum) if value < minimum else abs(value - maximum)
    span = max(maximum - minimum, 1e-6)
    score = max(15.0, 55.0 - min(40.0, (distance / span) * 100.0))
    return "Out-of-distribution", score, "Outside observed training range"


def evaluate_categorical_value(
    feature_name: str,
    value,
    allowed_values: list[str] | None,
) -> tuple[str, float, str]:
    normalized_value = str(value).strip().lower()
    if not normalized_value:
        return "Missing", 0.0, f"{feature_name} is missing"

    if not allowed_values:
        return (
            "Unprofiled",
            DEFAULT_PROFILE_SCORE,
            "No training category list is available",
        )

    normalized_allowed = [str(option).strip().lower() for option in allowed_values]
    if normalized_value in normalized_allowed:
        return "Known", 100.0, "Seen in training categories"

    return "Unseen", 20.0, "Category not seen during training"


def evaluate_source_reliability(source_diagnostics: dict | None) -> tuple[float, list[str]]:
    if not source_diagnostics:
        return DEFAULT_PROFILE_SCORE, ["No source diagnostics available"]

    score = 100.0
    notes: list[str] = []

    status = str(source_diagnostics.get("status", "")).strip().lower()
    if status == "outside_cauvery_delta":
        score -= 45.0
        notes.append("Selected location is outside Cauvery delta; live updates are limited")

    issue_notes = source_diagnostics.get("issue_notes", [])
    if isinstance(issue_notes, list) and issue_notes:
        score -= min(24.0, 6.0 * len(issue_notes))
        notes.append(f"{len(issue_notes)} source issue note(s) recorded")

    fallback_features = source_diagnostics.get("fallback_features", [])
    if isinstance(fallback_features, list) and fallback_features:
        score -= min(20.0, 4.0 * len(fallback_features))
        notes.append(
            "Fallback values used for: " + ", ".join(sorted(set(fallback_features)))
        )

    soil_source = str(source_diagnostics.get("soil_moisture_source", "")).strip().lower()
    if "fallback" in soil_source:
        score -= 8.0
        notes.append("Soil moisture used fallback source")
    if "unavailable" in soil_source:
        score -= 12.0
        notes.append("Soil moisture source unavailable")

    indices_source = str(source_diagnostics.get("indices_source", "")).strip().lower()
    if any(token in indices_source for token in ["no recent", "failed", "unavailable"]):
        score -= 12.0
        notes.append("Satellite indices are incomplete or unavailable")

    nasa_source = str(source_diagnostics.get("nasa_power_source", "")).strip().lower()
    if any(token in nasa_source for token in ["failed", "empty", "unavailable"]):
        score -= 15.0
        notes.append("Weather source is incomplete or unavailable")

    score = max(20.0, min(100.0, score))
    if not notes:
        notes.append("All configured live sources responded normally")

    return score, notes


def format_profile_band(profile: dict[str, float] | None, lower_key: str, upper_key: str) -> str:
    if not profile:
        return "N/A"
    return f"{profile[lower_key]:.3f} to {profile[upper_key]:.3f}"


def build_prediction_verification(
    model_input: dict[str, float | str],
    numeric_features: list[str],
    categorical_features: list[str],
    crop_options: list[str],
    season_options: list[str],
    stage_options: list[str],
    numeric_profiles: dict[str, dict[str, float]],
    source_diagnostics: dict | None,
):
    rows: list[dict[str, str | float]] = []
    scores: list[float] = []

    allowed_by_feature = {
        "crop_type": crop_options,
        "season": season_options or DEFAULT_SEASONS,
        "growth_stage": stage_options or DEFAULT_GROWTH_STAGES,
    }

    for feature in numeric_features:
        numeric_value = to_valid_float(model_input.get(feature))
        profile = numeric_profiles.get(feature)
        status, score, reason = evaluate_numeric_value(feature, numeric_value, profile)
        scores.append(score)

        value_display = "Missing" if numeric_value is None else f"{numeric_value:.4f}"
        rows.append(
            {
                "feature": feature,
                "value": value_display,
                "core_band_p05_p95": format_profile_band(profile, "p05", "p95"),
                "observed_min_max": format_profile_band(profile, "min", "max"),
                "status": status,
                "score": round(score, 1),
                "note": reason,
            }
        )

    for feature in categorical_features:
        value = model_input.get(feature, "")
        status, score, reason = evaluate_categorical_value(
            feature,
            value,
            allowed_by_feature.get(feature),
        )
        scores.append(score)
        rows.append(
            {
                "feature": feature,
                "value": str(value),
                "core_band_p05_p95": "N/A",
                "observed_min_max": "N/A",
                "status": status,
                "score": round(score, 1),
                "note": reason,
            }
        )

    input_score = float(np.mean(scores)) if scores else 0.0
    source_score, source_notes = evaluate_source_reliability(source_diagnostics)
    overall_score = (0.70 * input_score) + (0.30 * source_score)

    return pd.DataFrame(rows), input_score, source_score, overall_score, source_notes


def confidence_label(score: float) -> str:
    if score >= 85.0:
        return "High"
    if score >= 65.0:
        return "Medium"
    return "Low"


@st.cache_data(show_spinner=False)
def load_disaster_scenarios(scenarios_path: Path) -> pd.DataFrame | None:
    if not scenarios_path.exists():
        return None
    try:
        return pd.read_csv(scenarios_path)
    except Exception:
        return None


def apply_disaster_factors_to_input(
    model_input: dict[str, float | str],
    disaster_row: pd.Series,
) -> dict[str, float | str]:
    """
    Apply disaster scenario factors to input features.
    Factors like rainfall_factor=0.40 mean multiply rainfall by 0.40 (drought).
    """
    adjusted = model_input.copy()

    feature_factors = {
        "rainfall": "rainfall_factor",
        "soil_moisture": "soil_moisture_factor",
        "NDVI": "ndvi_factor",
        "GNDVI": "ndvi_factor",  # Assume green indices respond similarly
        "SAVI": "ndvi_factor",
        "temperature": "temperature_factor",
    }

    for feature, factor_col in feature_factors.items():
        if feature in adjusted:
            try:
                current_value = to_valid_float(adjusted[feature])
                if current_value is not None and factor_col in disaster_row.index:
                    factor = float(disaster_row[factor_col])
                    adjusted[feature] = current_value * factor
            except (TypeError, ValueError):
                continue

    return adjusted


def main() -> None:
    st.set_page_config(page_title="Yield Predictor", layout="centered")
    st.title("Crop Yield Prediction")
    st.write("Enter field conditions to estimate expected crop yield.")

    model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None
    artifact = load_model_artifact(MODEL_PATH, model_mtime)
    if artifact is None:
        st.warning("Model file not found. Run: `python train_model.py`")
        st.stop()

    pipeline = artifact["pipeline"]
    numeric_features = artifact.get("numeric_features", [])
    categorical_features = artifact.get("categorical_features", [])
    crop_options = artifact.get("crop_options", [])
    season_options = normalize_season_options(artifact.get("season_options", []))
    stage_options = artifact.get("stage_options", [])
    expected_features = set(numeric_features + categorical_features)
    uses_area_feature = "Area (metre sq)" in numeric_features

    numeric_defaults = {
        "latitude": 22.62,
        "longitude": 88.49,
        "NDVI": 0.45,
        "GNDVI": 0.40,
        "NDWI": -0.30,
        "SAVI": 0.55,
        "soil_moisture": 30.0,
        "temperature": 25.0,
        "rainfall": 10.0,
        "Area (metre sq)": ONE_HECTARE_M2,
        "days_since_sowing": 60.0,
        "stage_progress": 0.5,
    }

    initialize_widget_state(
        numeric_features,
        categorical_features,
        numeric_defaults,
        crop_options,
        season_options,
        stage_options,
    )

    reference_data = load_reference_data(DATASET_PATH)
    numeric_profiles = load_numeric_feature_profiles(DATASET_PATH, tuple(numeric_features))
    disaster_scenarios = load_disaster_scenarios(DISASTER_SCENARIOS_PATH)

    st.subheader("Select location in Cauvery delta")
    st.caption(
        "Click the map to fetch NDVI/GNDVI/NDWI/SAVI for the surrounding 1 hectare "
        "(Google Earth Engine when available), plus weather from NASA POWER, "
        "soil moisture from ISRIC SoilGrids, and area."
    )
    st.caption("Green overlay indicates cropland mask (farmland coverage).")
    st.caption(
        "Blue overlay uses 785143 subdistrict boundaries to show Cauvery-zone districts blockwise."
    )

    ee_project_id = (os.getenv("EE_PROJECT") or DEFAULT_EE_PROJECT_ID).strip()
    st.session_state["ee_project_id"] = ee_project_id
    os.environ["EE_PROJECT"] = ee_project_id
    st.caption(f"Using Earth Engine project: {ee_project_id}")

    if not ee_project_id:
        st.info(
            "Set Earth Engine Project ID to enable live satellite indices and cropland masking. "
            "Without it, the app falls back to local/open data where possible."
        )

    folium_module, st_folium_function = load_map_dependencies()

    if "cropland_coverage_percent" not in st.session_state:
        st.session_state["cropland_coverage_percent"] = None
    if "source_diagnostics" not in st.session_state:
        st.session_state["source_diagnostics"] = None
    if "admin_block_layer_status" not in st.session_state:
        st.session_state["admin_block_layer_status"] = None
    if "admin_block_names" not in st.session_state:
        st.session_state["admin_block_names"] = []

    if folium_module is None or st_folium_function is None:
        st.info(
            "Map click support is unavailable. Install `folium` and `streamlit-folium`, then rerun the app."
        )
    else:
        st.session_state["cropland_layer_status"] = None
        map_view = folium_module.Map(
            location=CAUVERY_DELTA_CENTER,
            zoom_start=8,
            tiles="CartoDB positron",
        )
        folium_module.TileLayer("OpenStreetMap", name="OpenStreetMap", control=True).add_to(map_view)

        folium_module.Rectangle(
            bounds=[
                [CAUVERY_DELTA_BOUNDS["min_lat"], CAUVERY_DELTA_BOUNDS["min_lon"]],
                [CAUVERY_DELTA_BOUNDS["max_lat"], CAUVERY_DELTA_BOUNDS["max_lon"]],
            ],
            fill=True,
            fill_opacity=0.12,
        ).add_to(map_view)

        cropland_tile_url, cropland_layer_status = fetch_cropland_mask_tile_url(ee_project_id)
        if cropland_tile_url is not None:
            folium_module.TileLayer(
                tiles=cropland_tile_url,
                attr="Google Earth Engine - ESA WorldCover 2021",
                name=CROPLAND_LAYER_NAME,
                overlay=True,
                control=True,
                opacity=0.60,
                show=True,
            ).add_to(map_view)
            st.session_state["cropland_layer_status"] = "Cropland mask layer enabled"
        else:
            st.session_state["cropland_layer_status"] = cropland_layer_status

        block_geojson, block_status, block_names = load_cauvery_block_geojson(
            str(TN_ADMIN_SHAPEFILE_PATH)
        )
        if block_geojson is not None:
            folium_module.GeoJson(
                data=block_geojson,
                name=TN_ADMIN_LAYER_NAME,
                style_function=lambda _: {
                    "color": "#2563eb",
                    "weight": 1.2,
                    "fillColor": "#60a5fa",
                    "fillOpacity": 0.10,
                },
                highlight_function=lambda _: {
                    "color": "#1d4ed8",
                    "weight": 2.0,
                    "fillOpacity": 0.18,
                },
                tooltip=folium_module.GeoJsonTooltip(
                    fields=["district_name", "block_name", "block_code", "admin_level"],
                    aliases=["District", "Block", "Block code", "Admin level"],
                    sticky=False,
                    labels=True,
                ),
            ).add_to(map_view)

        st.session_state["admin_block_layer_status"] = block_status
        st.session_state["admin_block_names"] = block_names

        selected_location = st.session_state.get("selected_location")
        if selected_location is not None:
            folium_module.Marker(
                location=[selected_location[0], selected_location[1]],
                tooltip="Selected location",
            ).add_to(map_view)
            folium_module.Circle(
                location=[selected_location[0], selected_location[1]],
                radius=ONE_HECTARE_BUFFER_METERS,
                color="#f59e0b",
                fill=True,
                fill_opacity=0.08,
                weight=2,
                tooltip="1-hectare buffer",
            ).add_to(map_view)

        folium_module.LayerControl(collapsed=False).add_to(map_view)

        map_output, render_warning = render_interactive_map(st_folium_function, map_view)

        if render_warning:
            st.warning(
                f"{render_warning} Showing fallback map view without click capture."
            )
            render_map_fallback(map_view)

        clicked = map_output.get("last_clicked")

        if clicked is not None:
            clicked_lat = round(float(clicked["lat"]), 6)
            clicked_lon = round(float(clicked["lng"]), 6)
            current_click = (clicked_lat, clicked_lon)
            previous_click = st.session_state.get("last_map_click")

            if current_click != previous_click:
                st.session_state["last_map_click"] = current_click
                st.session_state["selected_location"] = current_click

                if "latitude" in numeric_features:
                    st.session_state[widget_key("num", "latitude")] = clicked_lat
                if "longitude" in numeric_features:
                    st.session_state[widget_key("num", "longitude")] = clicked_lon

                if not is_in_cauvery_delta(clicked_lat, clicked_lon):
                    st.session_state["cropland_coverage_percent"] = None
                    st.session_state["source_diagnostics"] = {
                        "status": "outside_cauvery_delta",
                        "latitude": clicked_lat,
                        "longitude": clicked_lon,
                        "earth_engine_project_id": ee_project_id,
                    }
                    st.session_state["map_status"] = {
                        "type": "warning",
                        "message": (
                            "Selected point is outside the Cauvery delta boundary. "
                            "Only latitude and longitude were updated."
                        ),
                    }
                else:
                    with st.spinner(
                        "Fetching satellite/weather values for surrounding 1 hectare..."
                    ):
                        (
                            numeric_updates,
                            source_notes,
                            issue_notes,
                            nearest_record,
                            cropland_coverage_percent,
                            diagnostics,
                        ) = (
                            gather_one_hectare_features(
                                clicked_lat,
                                clicked_lon,
                                numeric_features,
                                reference_data,
                                ee_project_id,
                            )
                        )

                    st.session_state["cropland_coverage_percent"] = cropland_coverage_percent
                    st.session_state["source_diagnostics"] = diagnostics

                    apply_numeric_updates_to_state(numeric_updates, numeric_features)

                    if nearest_record is not None:
                        apply_categorical_values_from_record(
                            nearest_record,
                            categorical_features,
                            crop_options,
                            season_options,
                            stage_options,
                        )

                    if "latitude" in numeric_features:
                        st.session_state[widget_key("num", "latitude")] = clicked_lat
                    if "longitude" in numeric_features:
                        st.session_state[widget_key("num", "longitude")] = clicked_lon

                    status_type = (
                        "success"
                        if numeric_updates or cropland_coverage_percent is not None
                        else "info"
                    )
                    message_parts = [
                        (
                            "Updated feature values for the surrounding 1 hectare at "
                            f"{clicked_lat:.6f}, {clicked_lon:.6f}."
                        )
                    ]

                    if cropland_coverage_percent is not None:
                        message_parts.append(
                            f"Cropland coverage in selected 1-hectare buffer: "
                            f"{cropland_coverage_percent:.1f}%."
                        )

                    if source_notes:
                        message_parts.append("Sources: " + "; ".join(source_notes) + ".")
                    if issue_notes:
                        message_parts.append("Notes: " + "; ".join(issue_notes) + ".")

                    st.session_state["map_status"] = {
                        "type": status_type,
                        "message": " ".join(message_parts),
                    }

    selected_location = st.session_state.get("selected_location")
    if selected_location is not None:
        st.write(
            f"Selected coordinates: {selected_location[0]:.6f}, {selected_location[1]:.6f}"
        )

    map_status = st.session_state.get("map_status")
    if map_status:
        if map_status.get("type") == "success":
            st.success(map_status.get("message", ""))
        elif map_status.get("type") == "warning":
            st.warning(map_status.get("message", ""))
        else:
            st.info(map_status.get("message", ""))

    cropland_layer_status = st.session_state.get("cropland_layer_status")
    if cropland_layer_status:
        st.caption(f"Cropland layer status: {cropland_layer_status}")

    admin_block_layer_status = st.session_state.get("admin_block_layer_status")
    if admin_block_layer_status:
        st.caption(f"Administrative block layer status: {admin_block_layer_status}")

    admin_block_names = st.session_state.get("admin_block_names", [])
    if admin_block_names:
        with st.expander("Cauvery layer block names", expanded=False):
            st.write(", ".join(admin_block_names))

    cropland_coverage_percent = st.session_state.get("cropland_coverage_percent")
    if cropland_coverage_percent is not None:
        st.metric(
            "Cropland coverage in selected 1-hectare buffer",
            f"{float(cropland_coverage_percent):.1f}%",
        )

    source_diagnostics = st.session_state.get("source_diagnostics")
    if source_diagnostics:
        with st.expander("Data source diagnostics", expanded=False):
            st.json(source_diagnostics)

    if uses_area_feature:
        st.info("Prediction is configured for the surrounding 1 hectare (10,000 sq m).")
    else:
        st.info(
            "Model does not include an explicit area feature. Assuming historical `yield` values "
            f"correspond to {ASSUMED_TRAINING_YIELD_AREA_HECTARES:.0f} hectares, the app rescales "
            "output to a 1-hectare estimate."
        )

    season_key = widget_key("cat", "season")
    days_key = widget_key("num", "days_since_sowing")
    growth_stage_key = widget_key("cat", "growth_stage")
    stage_progress_key = widget_key("num", "stage_progress")

    if "growth_stage" in categorical_features:
        inferred_season = st.session_state.get(
            season_key,
            (season_options or DEFAULT_SEASONS)[0],
        )
        inferred_days = float(st.session_state.get(days_key, numeric_defaults.get("days_since_sowing", 0.0)))
        inferred_stage, inferred_progress = infer_growth_stage_from_days(inferred_days, inferred_season)
        st.session_state[growth_stage_key] = inferred_stage
        if "stage_progress" in numeric_features:
            st.session_state[stage_progress_key] = inferred_progress

    model_input: dict[str, float | str] = {}
    col1, col2 = st.columns(2)

    for index, feature in enumerate(numeric_features):
        key = widget_key("num", feature)
        target_col = col1 if index % 2 == 0 else col2
        with target_col:
            if feature == "stage_progress":
                model_input[feature] = st.number_input(
                    feature,
                    key=key,
                    format="%.6f",
                    disabled=True,
                )
            else:
                model_input[feature] = st.number_input(feature, key=key, format="%.6f")

    for feature in categorical_features:
        key = widget_key("cat", feature)
        if feature == "crop_type":
            if crop_options:
                if st.session_state.get(key) not in crop_options:
                    st.session_state[key] = crop_options[0]
                model_input[feature] = st.selectbox("Crop Type", options=crop_options, key=key)
            else:
                model_input[feature] = st.text_input("Crop Type", key=key)
            continue

        if feature == "season":
            available_seasons = season_options or DEFAULT_SEASONS
            if st.session_state.get(key) not in available_seasons:
                st.session_state[key] = available_seasons[0]
            model_input[feature] = st.selectbox("Season", options=available_seasons, key=key)
            continue

        if feature == "growth_stage":
            current_season = model_input.get("season", (season_options or DEFAULT_SEASONS)[0])
            days_value = float(model_input.get("days_since_sowing", 0.0))
            derived_stage, derived_progress = infer_growth_stage_from_days(days_value, current_season)
            model_input[feature] = derived_stage
            if "stage_progress" in numeric_features:
                model_input["stage_progress"] = derived_progress

            auto_stage_key = f"{key}_auto"
            st.session_state[auto_stage_key] = derived_stage
            st.text_input(
                "Growth Stage (auto)",
                key=auto_stage_key,
                disabled=True,
            )
            st.caption(
                f"Auto-derived from days_since_sowing and season; stage_progress={derived_progress:.3f}."
            )
            continue

        model_input[feature] = st.text_input(feature, key=key)

    if st.button("Predict Yield", type="primary"):
        if "crop_type" in model_input:
            model_input["crop_type"] = str(model_input["crop_type"]).strip().lower()
        if "season" in model_input:
            model_input["season"] = str(model_input["season"]).strip().lower()

        features = build_feature_row(model_input, expected_features)
        if expected_features:
            missing_features = expected_features.difference(set(features.columns))
            if missing_features:
                st.error(
                    "Model is missing required input columns: "
                    + ", ".join(sorted(missing_features))
                )
                st.stop()

        verification_df = pd.DataFrame()
        try:
            prediction = float(pipeline.predict(features)[0])
            st.session_state["latest_prediction_raw"] = prediction

            if uses_area_feature:
                st.success(
                    f"Predicted Yield for surrounding 1 hectare: {prediction:.2f} Metric tons"
                )
            else:
                predicted_for_assumed_area = prediction
                predicted_per_hectare = (
                    predicted_for_assumed_area / ASSUMED_TRAINING_YIELD_AREA_HECTARES
                )
                st.success(
                    f"Estimated Yield for surrounding 1 hectare: {predicted_per_hectare:.2f} Metric tons"
                )
                if cropland_coverage_percent is not None:
                    effective_yield = predicted_per_hectare * (
                        float(cropland_coverage_percent) / 100.0
                    )
                    st.info(
                        f"Cropland-adjusted 1-hectare yield estimate: {effective_yield:.2f} Metric tons "
                        f"({float(cropland_coverage_percent):.1f}% cropland coverage)."
                    )
                st.caption(
                    "Interpretation note: raw model output is treated as total yield for "
                    f"{ASSUMED_TRAINING_YIELD_AREA_HECTARES:.0f} hectares and then converted to per-hectare. "
                    f"Raw model output: {predicted_for_assumed_area:.2f} metric tons for "
                    f"{ASSUMED_TRAINING_YIELD_AREA_HECTARES:.0f} hectares."
                )

            if "crop_type" in categorical_features and crop_options:
                recommendations_df = build_crop_recommendation_table(
                    pipeline,
                    model_input,
                    crop_options,
                    expected_features,
                    uses_area_feature,
                )

                if not recommendations_df.empty:
                    best_row = recommendations_df.iloc[0]

                    st.subheader("Crop recommendation")
                    st.success(
                        "Recommended crop for current conditions: "
                        f"{str(best_row['crop_type']).title()} "
                        f"({float(best_row['predicted_yield_mt_per_hectare']):.2f} MT/ha)"
                    )

            (
                verification_df,
                input_score,
                source_score,
                overall_score,
                source_notes,
            ) = build_prediction_verification(
                model_input,
                numeric_features,
                categorical_features,
                crop_options,
                season_options,
                stage_options,
                numeric_profiles,
                source_diagnostics,
            )

            yield_profile = numeric_profiles.get("yield")
            yield_status, yield_score, yield_reason = evaluate_numeric_value(
                "yield",
                prediction,
                yield_profile,
            )
            verification_df.loc[len(verification_df)] = {
                "feature": "model_output_yield_raw",
                "value": f"{prediction:.4f}",
                "core_band_p05_p95": format_profile_band(yield_profile, "p05", "p95"),
                "observed_min_max": format_profile_band(yield_profile, "min", "max"),
                "status": yield_status,
                "score": round(yield_score, 1),
                "note": f"Target distribution check: {yield_reason}",
            }

            st.subheader("Prediction verification")
            st.caption(
                "This is a per-run reliability check based on training distribution and source health, "
                "not guaranteed real-world ground-truth accuracy."
            )

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Input profile score", f"{input_score:.1f}/100")
            metric_col2.metric("Source reliability", f"{source_score:.1f}/100")
            metric_col3.metric(
                "Overall confidence",
                f"{overall_score:.1f}/100 ({confidence_label(overall_score)})",
            )

            if confidence_label(overall_score) == "High":
                st.success("Confidence check: High")
            elif confidence_label(overall_score) == "Medium":
                st.warning("Confidence check: Medium")
            else:
                st.error("Confidence check: Low")

            if source_notes:
                st.caption("Source notes: " + "; ".join(source_notes))

            display_df = verification_df[verification_df["status"] != "Unprofiled"]
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.divider()
    st.subheader("Evaluate for Historical Disaster")
    st.caption(
        "Select a past drought or flood event to see how those conditions would have impacted yield."
    )

    if disaster_scenarios is not None and not disaster_scenarios.empty:
        disaster_choice = st.selectbox(
            "Select a disaster scenario:",
            options=disaster_scenarios.index,
            format_func=lambda idx: (
                f"{disaster_scenarios.loc[idx, 'year']} - "
                f"{disaster_scenarios.loc[idx, 'disaster_type'].upper()} "
                f"({disaster_scenarios.loc[idx, 'description']})"
            ),
        )

        disaster_row = disaster_scenarios.iloc[disaster_choice]
        expected_loss = float(disaster_row.get("expected_yield_loss_percent", 0.0))

        if st.button(
            f"Evaluate for {disaster_row['year']} {disaster_row['disaster_type'].upper()}",
            type="secondary",
        ):
            adjusted_input = apply_disaster_factors_to_input(model_input, disaster_row)
            adjusted_features = build_feature_row(adjusted_input, expected_features)

            if expected_features:
                missing_features = expected_features.difference(
                    set(adjusted_features.columns)
                )
                if missing_features:
                    st.error(
                        "Adjusted features missing required columns: "
                        + ", ".join(sorted(missing_features))
                    )
                    st.stop()

            try:
                disaster_prediction = float(pipeline.predict(adjusted_features)[0])

                st.subheader(
                    f"Yield Prediction under {disaster_row['year']} "
                    f"{disaster_row['disaster_type'].upper()} Conditions"
                )

                if uses_area_feature:
                    disaster_yield_per_hectare = disaster_prediction
                else:
                    disaster_yield_per_hectare = disaster_prediction / ASSUMED_TRAINING_YIELD_AREA_HECTARES

                st.warning(
                    f"Predicted yield under {disaster_row['disaster_type']} stress: "
                    f"{disaster_yield_per_hectare:.2f} metric tons per hectare"
                )

                if not verification_df.empty and "model_output_yield_raw" in verification_df.columns:
                    normal_yield = to_valid_float(
                        float(
                            verification_df[verification_df["feature"] == "model_output_yield_raw"][
                                "value"
                            ].values[0]
                            if len(
                                verification_df[
                                    verification_df["feature"] == "model_output_yield_raw"
                                ]
                            )
                            > 0
                            else prediction
                        )
                    )
                else:
                    normal_yield = prediction

                loss_ratio = (
                    (normal_yield - disaster_prediction) / (normal_yield or 1.0)
                    if normal_yield
                    else 0.0
                )
                loss_percent = loss_ratio * 100.0

                col_disaster1, col_disaster2, col_disaster3 = st.columns(3)
                col_disaster1.metric(
                    "Normal conditions yield",
                    f"{(normal_yield / ASSUMED_TRAINING_YIELD_AREA_HECTARES if not uses_area_feature else normal_yield):.2f} MT/ha",
                )
                col_disaster2.metric(
                    "Disaster-stressed yield",
                    f"{disaster_yield_per_hectare:.2f} MT/ha",
                )
                col_disaster3.metric(
                    "Expected loss",
                    f"{loss_percent:.1f}%",
                    delta=f"-{loss_percent:.1f}%",
                )

                st.info(
                    f"**Scenario details:** {disaster_row['description']}\n\n"
                    f"Under {disaster_row['year']} conditions, rainfall was adjusted to "
                    f"{float(disaster_row['rainfall_factor']):.2f}x, "
                    f"soil moisture to {float(disaster_row['soil_moisture_factor']):.2f}x, "
                    f"vegetation to {float(disaster_row['ndvi_factor']):.2f}x normal. "
                    f"Model expects ~{expected_loss:.0f}% yield loss during such stress."
                )

            except Exception as exc:
                st.error(f"Disaster evaluation failed: {exc}")
    else:
        st.info("No disaster scenarios available. Create disaster_scenarios.csv to enable this feature.")


if __name__ == "__main__":
    main()
