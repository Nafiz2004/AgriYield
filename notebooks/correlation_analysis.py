
## IMPORT BASIC LIBRIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

## DATASET LOADING
from config import RAW_DATASET_FILE
dataset = pd.read_csv(RAW_DATASET_FILE)

## HISTOGRAM
dataset.hist(bins = 50, figsize = (12, 8))
plt.show()

plt.title("Area")
np.log1p(dataset["Area"]).hist(bins=50, figsize=(10,4))
plt.show()

plt.title("Production")
np.log1p(dataset["Production"]).hist(bins=50, figsize = (10,4))
plt.show()

## CORR MATRIX
corr_matrix = dataset.corr(numeric_only = True)
print(corr_matrix["Production"].sort_values(ascending = False))

## SCATTER MATRIX
from pandas.plotting import scatter_matrix
values = ["Production", "Area", "Avg Temp", "AP Ratio", "Avg Humidity"]
scatter_matrix(dataset[values], figsize = (14, 8))
