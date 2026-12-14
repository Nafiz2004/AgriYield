
## IMPORT IMPORTANT LIBRIES
import joblib
from config import MODELS_DIR
from data_preprocessing import data_preprocessing
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

## EVALUATION FUCNTION
def model_evaluation():

    X_train, X_test, y_train, y_test = data_preprocessing()
    best_model = joblib.load(MODELS_DIR / "best_model.joblib")

    ## PREDICTION
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    ## OVER/UNDER FITTING CHECK
    train_r2_score = r2_score(y_train, y_train_pred)
    test_r2_score = r2_score(y_test, y_test_pred)

    ## MODEL PERFORMANCE CHECK
    test_rmse_score = root_mean_squared_error(y_test, y_test_pred)
    test_mae_score = mean_absolute_error(y_test, y_test_pred)

    ## DISPLAY RESULT
    print(f"Train and Test r2_score : {train_r2_score} and {test_r2_score}")
    print(f"Performance Check RMSE vs MAE : {test_rmse_score} and {test_mae_score}")


if __name__ == "__main__":
    model_evaluation()
