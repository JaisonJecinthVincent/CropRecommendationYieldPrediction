import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "yield"
DROP_COLUMNS = ["field_id", "date_of_image", "Area (metre sq)", "Unnamed: 14"]
AREA_SOURCE_COLUMN = "Unnamed: 13"
AREA_COLUMN = "Area (metre sq)"

df = pd.read_csv(r"D:\Machine_Learning_Project\Code'\yield_prediction_dataset.csv")
print(df.nunique())
print(df['crop_type'].unique())
print(df['date_of_image'].unique())
print(df['crop_type'].value_counts())
