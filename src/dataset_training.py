
## IMPORTANT MODELS
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from data_pipeline import preprocessing_pipeline


## MODEL PIPELINES
model_pipelines = {

    "Linear": Pipeline([
        ("prep", preprocessing_pipeline()),
        ("reg", Ridge(alpha=1.0)),
    ]),
    "Polynomial": Pipeline([
        ("prep", preprocessing_pipeline()),
        ("poly", PolynomialFeatures(degree=2)),
        ("reg", Ridge(alpha=10.0)),
    ]),
    "SVR": Pipeline([
        ("prep", preprocessing_pipeline()),
        ("reg", SVR(kernel = "rbf", C=100)),
    ]),
    "RandomForest": Pipeline([
        ("prep", preprocessing_pipeline()),
        ("reg", RandomForestRegressor(n_estimators=200, random_state=42)),
    ]),
    "DecisionTree": Pipeline([
        ("prep", preprocessing_pipeline()),
        ("reg", DecisionTreeRegressor(random_state=42))
    ])
}


## TRAINING MODELS

from sklearn.model_selection import cross_val_score
from data_preprocessing import data_preprocessing
from config import MODELS_DIR
import joblib

def model_training():

    X_train, X_test, y_train, y_test = data_preprocessing()
    best_model = None
    best_score = -100
    score_sheet = {}

    print("Model is testing..")

    for name, model in model_pipelines.items():
        scores = cross_val_score(model, X_train, y_train,scoring ="r2", cv= 5)
        avg_score = scores.mean()

        score_sheet[name] = avg_score

        if avg_score > best_score:
            best_score = avg_score
            best_model = model

    best_model.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents = True, exist_ok = True)
    joblib.dump(best_model, MODELS_DIR/ "best_model.joblib")

    print(score_sheet)


if __name__ == "__main__":
    model_training()
