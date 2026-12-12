
"""
### DATASET NOTES (SPAS-Dataset-BD.csv) ###
- Target ('AP Ratio'): Production / Area (yield in tons/acre).
- Weather Columns: Contains'Avg/Max/Min Tempreture', 'Avg/Min-relative/Max-relative Humidity'.

"""

## IMPORT BASIC LIBRIES
import numpy as np
import pandas as pd

## DATASET LOADING
from config import RAW_DATASET_FILE
dataset = pd.read_csv(RAW_DATASET_FILE)

## BASIC DATASET COMMAND
print(dataset)
print(dataset.head())
print(dataset.describe())
print(dataset.info())

## DATASET CONTENT VARIETY
for indx, col in enumerate(dataset.columns):
    print(f"############### {indx} ########### {col} #################")
    count = dataset[col].value_counts()
    summary_dataset = pd.DataFrame({
        "Count" : count,
        "Percentage": (count / len(dataset)) * 100
    })
    print(summary_dataset)
    print()

## DATASET INSIDE INFO
print(dataset.duplicated().sum())
print(dataset.shape)

missing_summary = pd.DataFrame({
    "Missing_Count": dataset.isnull().sum(),
    "Dtype": dataset.dtypes,
    "Unique_Count": dataset.nunique()
})
print(missing_summary)

## 0 VALUE ANALYSIS
for col in dataset.columns:
    print(f"{col} -> {(dataset[col] == 0).sum()}")

## COLUMN MANIPULATION
calc_yield = dataset["Production"] / dataset["Area"]
print(calc_yield)
