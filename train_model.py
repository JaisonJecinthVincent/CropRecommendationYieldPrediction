import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "yield"
DROP_COLUMNS = ["Unnamed: 14"]
AREA_SOURCE_COLUMN = "Unnamed: 13"
AREA_COLUMN = "Area (metre sq)"
MODEL_EXCLUDE_COLUMNS = ["field_id", "date_of_image", "date", "assumed_sowing_date"]
SEASON_SOWING_REFERENCE = {
    "kuruvai": (6, 15),
    "samba": (10, 1),
    "thaladi": (2, 1),
}
SEASON_ASSUMED_DURATION_DAYS = {
    "kuruvai": 120,
    "samba": 150,
    "thaladi": 130,
}

RAW_REQUIRED_COLUMNS = [
    "field_id",
    "date_of_image",
    "latitude",
    "longitude",
    "soil_moisture",
    "temperature",
    "rainfall",
    "crop_type",
    TARGET_COLUMN,
]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if AREA_SOURCE_COLUMN in df.columns:
        df = df.rename(columns={AREA_SOURCE_COLUMN: AREA_COLUMN})

    missing_required = [column for column in RAW_REQUIRED_COLUMNS if column not in df.columns]
    if missing_required:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(sorted(missing_required))
        )

    cols_to_drop = [column for column in DROP_COLUMNS if column in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    df["date"] = pd.to_datetime(df["date_of_image"], dayfirst=True, errors="coerce")
    df = df[df["date"].notna()].copy()
    df["season"] = df["date"].dt.month.apply(infer_season_from_month)
    df = add_assumed_stage_features(df)

    numeric_columns = [
        "latitude",
        "longitude",
        "soil_moisture",
        "temperature",
        "rainfall",
        TARGET_COLUMN,
        AREA_COLUMN,
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["crop_type"] = df["crop_type"].astype(str).str.strip().str.lower()

    required_non_null = [
        "field_id",
        "crop_type",
        "date",
        "latitude",
        "longitude",
        "soil_moisture",
        "temperature",
        "rainfall",
        TARGET_COLUMN,
    ]
    df = df.dropna(subset=required_non_null)
    df = df.sort_values(["field_id", "crop_type", "date"]).reset_index(drop=True)

    return df


def infer_season_from_month(month: int) -> str:
    if month in {6, 7, 8, 9}:
        return "kuruvai"
    if month in {10, 11, 12, 1}:
        return "samba"
    return "thaladi"


def infer_growth_stage(stage_progress: float) -> str:
    if stage_progress < 0.20:
        return "establishment"
    if stage_progress < 0.50:
        return "vegetative"
    if stage_progress < 0.80:
        return "reproductive"
    return "maturity"


def add_assumed_stage_features(df: pd.DataFrame) -> pd.DataFrame:
    stage_aware = df.copy()
    assumed_sowing_dates = []
    days_since_sowing_values = []
    stage_progress_values = []
    growth_stage_values = []

    for _, row in stage_aware.iterrows():
        season = str(row["season"]).strip().lower()
        observation_date = row["date"]

        sowing_month, sowing_day = SEASON_SOWING_REFERENCE.get(
            season,
            (int(observation_date.month), 1),
        )

        sowing_year = int(observation_date.year)
        if int(observation_date.month) < sowing_month:
            sowing_year -= 1

        sowing_date = pd.Timestamp(year=sowing_year, month=sowing_month, day=sowing_day)
        days_since_sowing = max(0, int((observation_date - sowing_date).days))

        duration_days = SEASON_ASSUMED_DURATION_DAYS.get(season, 120)
        stage_progress = min(1.0, max(0.0, days_since_sowing / duration_days))
        growth_stage = infer_growth_stage(stage_progress)

        assumed_sowing_dates.append(sowing_date)
        days_since_sowing_values.append(days_since_sowing)
        stage_progress_values.append(stage_progress)
        growth_stage_values.append(growth_stage)

    stage_aware["assumed_sowing_date"] = assumed_sowing_dates
    stage_aware["days_since_sowing"] = days_since_sowing_values
    stage_aware["stage_progress"] = stage_progress_values
    stage_aware["growth_stage"] = growth_stage_values
    return stage_aware


def cap_outliers_iqr(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    capped = df.copy()
    for column in numeric_columns:
        q1 = capped[column].quantile(0.25)
        q3 = capped[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        capped[column] = capped[column].clip(lower=lower, upper=upper)
    return capped


def build_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = RandomForestRegressor(n_estimators=500,  random_state=42)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ]
    )
    return pipeline


def print_feature_analysis(data: pd.DataFrame) -> None:
    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()
    if TARGET_COLUMN not in numeric_columns:
        return

    correlation = data[numeric_columns].corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    correlation = correlation.reindex(correlation.abs().sort_values(ascending=False).index)

    print("\nTop numeric features by absolute correlation with target:")
    if correlation.empty:
        print("No numeric predictors available for correlation analysis.")
        return

    print(correlation.head(10).to_string(float_format=lambda value: f"{value:.4f}"))


def get_feature_importance_df(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: RandomForestRegressor = pipeline.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values(by="importance", ascending=False)
    return importance_df


def print_and_save_reports(
    y_test: pd.Series,
    y_pred: np.ndarray,
    feature_importance_df: pd.DataFrame,
    report_dir: Path,
    top_features: int,
) -> None:
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    # Compatibility with older scikit-learn versions that do not support squared=False.
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\nRegression metrics:")
    print(f"R2  : {r2:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    print(f"\nTop {top_features} feature importances:")
    print(feature_importance_df.head(top_features).to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    # Optional approximation: convert continuous target into quantile-based bins and report classification metrics.
    y_test_bins = None
    y_pred_bins = None
    try:
        y_test_bins = pd.qcut(y_test, q=3, labels=["low", "medium", "high"], duplicates="drop")
        y_pred_bins = pd.qcut(y_pred, q=3, labels=["low", "medium", "high"], duplicates="drop")
        report = classification_report(y_test_bins, y_pred_bins, zero_division=0)
        print("\nBinned classification report (low/medium/high yield):")
        print(report)
    except ValueError:
        report = "Could not compute binned classification report (insufficient class variation)."
        print(f"\n{report}")

    report_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(
        [{"r2": r2, "mae": mae, "rmse": rmse}]
    )
    metrics_path = report_dir / "regression_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    feature_importance_path = report_dir / "feature_importance.csv"
    feature_importance_df.to_csv(feature_importance_path, index=False)

    classification_report_path = report_dir / "binned_classification_report.txt"
    classification_report_path.write_text(report, encoding="utf-8")

    if y_test_bins is not None and y_pred_bins is not None:
        labels = ["low", "medium", "high"]
        confusion_df = pd.DataFrame(
            confusion_matrix(y_test_bins, y_pred_bins, labels=labels),
            index=[f"actual_{label}" for label in labels],
            columns=[f"pred_{label}" for label in labels],
        )
        confusion_matrix_path = report_dir / "binned_confusion_matrix.csv"
        confusion_df.to_csv(confusion_matrix_path)
        print(f"Saved confusion matrix: {confusion_matrix_path}")

    print(f"Saved metrics report: {metrics_path}")
    print(f"Saved feature importance report: {feature_importance_path}")
    print(f"Saved binned classification report: {classification_report_path}")


def save_plots(
    data: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    feature_importance_df: pd.DataFrame,
    report_dir: Path,
    top_features: int,
) -> None:
    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Correlation heatmap for numeric columns.
    numeric_data = data.select_dtypes(include=["number"])
    if not numeric_data.empty:
        corr = numeric_data.corr(numeric_only=True)
        plt.figure(figsize=(12, 8))
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
        plt.title("Correlation Heatmap (Numeric Features)")
        plt.tight_layout()
        heatmap_path = plot_dir / "correlation_heatmap.png"
        plt.savefig(heatmap_path, dpi=150)
        plt.close()
        print(f"Saved plot: {heatmap_path}")

    top_df = feature_importance_df.head(top_features).sort_values(by="importance", ascending=True)
    if not top_df.empty:
        plt.figure(figsize=(10, 7))
        plt.barh(top_df["feature"], top_df["importance"], color="#2a9d8f")
        plt.title(f"Top {top_features} Feature Importances")
        plt.xlabel("Importance")
        plt.tight_layout()
        importance_plot_path = plot_dir / "feature_importance_top.png"
        plt.savefig(importance_plot_path, dpi=150)
        plt.close()
        print(f"Saved plot: {importance_plot_path}")

    prediction_df = pd.DataFrame({"actual": y_test.values, "predicted": y_pred})
    plt.figure(figsize=(8, 6))
    plt.scatter(prediction_df["actual"], prediction_df["predicted"], alpha=0.7, color="#264653")
    min_val = min(prediction_df["actual"].min(), prediction_df["predicted"].min())
    max_val = max(prediction_df["actual"].max(), prediction_df["predicted"].max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="crimson")
    plt.title("Actual vs Predicted Yield")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    actual_pred_path = plot_dir / "actual_vs_predicted.png"
    plt.savefig(actual_pred_path, dpi=150)
    plt.close()
    print(f"Saved plot: {actual_pred_path}")

    residuals = y_test.values - y_pred
    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, bins=20, kde=True, color="#e76f51")
    plt.title("Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    residual_path = plot_dir / "residual_distribution.png"
    plt.savefig(residual_path, dpi=150)
    plt.close()
    print(f"Saved plot: {residual_path}")

    try:
        labels = ["low", "medium", "high"]
        y_test_bins = pd.qcut(y_test, q=3, labels=labels, duplicates="drop")
        y_pred_bins = pd.qcut(y_pred, q=3, labels=labels, duplicates="drop")
        cm = confusion_matrix(y_test_bins, y_pred_bins, labels=labels)
        plt.figure(figsize=(7, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
        )
        plt.title("Binned Confusion Matrix (Yield)")
        plt.xlabel("Predicted class")
        plt.ylabel("Actual class")
        plt.tight_layout()
        confusion_plot_path = plot_dir / "binned_confusion_matrix.png"
        plt.savefig(confusion_plot_path, dpi=150)
        plt.close()
        print(f"Saved plot: {confusion_plot_path}")
    except ValueError:
        print("Skipped confusion matrix plot (insufficient class variation).")


def train_and_save_model(
    csv_path: Path,
    output_model_path: Path,
    report_dir: Path,
    top_features: int,
) -> None:
    data = load_dataset(csv_path)

    if AREA_COLUMN in data.columns and data[AREA_COLUMN].notna().sum() == 0:
        data = data.drop(columns=[AREA_COLUMN])
        print(f"Dropped '{AREA_COLUMN}' because it has no observed values in the dataset.")

    numeric_for_capping = [
        column
        for column in data.select_dtypes(include=["number"]).columns.tolist()
        if column != TARGET_COLUMN and column not in MODEL_EXCLUDE_COLUMNS
    ]

    existing_numeric_for_capping = [column for column in numeric_for_capping if column in data.columns]
    data = cap_outliers_iqr(data, existing_numeric_for_capping)

    print_feature_analysis(data)

    columns_to_drop_from_x = [TARGET_COLUMN] + [
        column for column in MODEL_EXCLUDE_COLUMNS if column in data.columns
    ]
    x = data.drop(columns=columns_to_drop_from_x)
    y = data[TARGET_COLUMN]

    numeric_features = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = x.select_dtypes(exclude=["number"]).columns.tolist()

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    feature_importance_df = get_feature_importance_df(pipeline)
    print_and_save_reports(y_test, y_pred, feature_importance_df, report_dir, top_features)
    save_plots(data, y_test, y_pred, feature_importance_df, report_dir, top_features)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "input_features": x.columns.tolist(),
            "crop_options": sorted(data["crop_type"].unique().tolist()),
            "season_options": sorted(data["season"].unique().tolist()) if "season" in data.columns else [],
            "stage_options": sorted(data["growth_stage"].unique().tolist()) if "growth_stage" in data.columns else [],
        },
        output_model_path,
    )
    print(f"Saved model artifact: {output_model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train crop yield prediction model")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("yield_prediction_dataset.csv"),
        help="Path to training CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/yield_prediction_pipeline.joblib"),
        help="Path to save trained model artifact",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("models/reports"),
        help="Directory to save model analysis reports",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=15,
        help="How many top feature importances to print",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_save_model(args.data, args.output, args.report_dir, args.top_features)


if __name__ == "__main__":
    main()
