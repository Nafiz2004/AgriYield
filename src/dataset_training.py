from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from data_preprocessing import build_preprocessor

models = {
    "Linear (Ridge)": Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("reg", Ridge(alpha=1.0)),
    ]),
    "Polynomial": Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("reg", Ridge(alpha=10.0)),
    ]),
    "SVR": Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("reg", SVR(C=10.0)),
    ]),
    "Random Forest": Pipeline([
        ("prep", build_preprocessor(scale_numeric=False)),
        ("reg", RandomForestRegressor(n_estimators=200, random_state=42)),
    ]),
}
