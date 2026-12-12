
## IMPORTANT LIBRIES
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

## PIPELINE
def preprocessing_pipeline():

    log_col = ["Area"]
    num_col = ["Avg Temp","Avg Humidity","Max Temp", "Min Temp","Max Relative Humidity", "Min Relative Humidity"]
    char_col = ["District", "Season","Crop Name","Transplant","Growth", "Harvest"]

    log_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "median")),
        ("log_transformer", FunctionTransformer(np.log1p, feature_names_out = "one-to-one")),
        ("scaler", StandardScaler())])

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "mean")),
        ("scaler", StandardScaler())])

    char_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown = "ignore"))])

    preprocessor = ColumnTransformer(
        transformers = [
        ("log", log_pipeline, log_col),
        ("num", num_pipeline, num_col),
        ("char", char_pipeline, char_col)],
        remainder = "drop")

    return preprocessor
