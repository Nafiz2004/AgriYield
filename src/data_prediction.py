
## IMPORTANT LIBRIES
import joblib
import pandas as pd
from config import MODELS_DIR

## PREDICTION NEW DATA
def predictor(new_dataset):
    best_model = joblib.load(MODELS_DIR/"best_model.joblib")
    prediction = best_model.predict(new_dataset)

    return prediction

## NEW DATASET CREATING FOR TESTING
# df = {
#     "Area" : [152018],
#     "District" : ["Bogura"],
#     "Season" : ["rabi"],
#     "Avg Temp" : [22],
#     "Avg Humidity" : [76.2],
#     "Crop Name" : ["Boro"],
#     "Transplant" : ["Nov"],
#     "Growth" : ["Dec to March"],
#     "Harvest" : ["April"],
#     "Max Temp" : [30],
#     "Min Temp" : [10],
#     "Max Relative Humidity": [68],
#     "Min Relative Humidity": [59],
# }
#
# test_dataset = pd.DataFrame(df)

if __name__ == "__main__":
    predictor()
