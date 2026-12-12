
## IMPORTANT LIBRIES
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import RAW_DATASET_FILE

## SPLITING
def data_preprocessing(test_size = 0.2, random_state = 42):
    dataset = pd.read_csv(RAW_DATASET_FILE)

    X = dataset.drop(columns=["Production", "AP Ratio"])
    y = dataset["Production"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    return X_train, X_test, y_train, y_test
