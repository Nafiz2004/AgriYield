
import numpy as np
import pandas as pd

## dataset loading
from config import RAW_DATASET_FILE
dataset = pd.read_csv(RAW_DATASET_FILE)

## playing with dataset
print(dataset)
