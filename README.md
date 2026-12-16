# AgriYield BD — Crop Production Prediction

A mini Machine Learning project that predicts agricultural crop production (in tons) across Bangladesh using key factors like District, Temperature, Humidity, Season, and cultivated Area, built on historical climate and farming data (`SPAS-Dataset-BD.csv`).

## Overview
Agriculture in Bangladesh depends heavily on regional weather patterns and seasonal shifts. The goal of this project is to take raw farming and weather records, clean them automatically through a preprocessing pipeline, and predict expected crop yield through a simple web interface—so anyone can upload a dataset and get instant predictions without touching code.

## Key Features
- **Automated Preprocessing Pipeline:** Uses a Scikit-Learn pipeline saved inside `best_model.joblib` to handle missing values, feature scaling, and One-Hot Encoding automatically on any new data.
- **Model Selection & Accuracy:** Evaluated 5 different regression algorithms (`Ridge`, `Polynomial Regression`, `SVR`, `Decision Tree`, and `Random Forest`) and trained the final production model using **Random Forest Regressor** based on test performance.
- **Simple Streamlit Web App:** Lets users upload a `.csv` or `.xlsx` dataset, generate crop production predictions in one click, explore basic crop and area visualizations, and download the predicted results as a CSV file.

## Model Results
Model R2 Scores:
- Random Forest: 0.9072 (90.72%)
- Decision Tree: 0.8706 (87.06%)
- Polynomial Regression: 0.7116 (71.16%)
- Linear Regression: 0.5524 (55.24%)
- SVR: -0.0394 (-3.94%)

## Project Structure
```
AgriYield/
├── app/
│   ├── app.py                    # Main Streamlit web interface
│   └── data_visualizations.py    # Crop & Area charts
├── datasets/
│   └── raw/                      # Original raw dataset (SPAS-Dataset-BD.csv)
├── models/
│   └── best_model.joblib         # Trained Random Forest pipeline
├── notebooks/
│   ├── correlation_analysis.py   # Feature correlation checks
│   └── dataset_understanding.py  # Initial data exploration
├── src/
│   ├── __init__.py
│   ├── config.py                 # Path configurations
│   ├── data_pipeline.py          # Imputer, scaler & encoder setup
│   ├── data_prediction.py        # Inference using best_model.joblib
│   ├── data_preprocessing.py     # Train/test splitting & data prep
│   ├── dataset_training.py       # Model training & saving
│   └── model_evaluation.py       # Overfitting & RMSE/MAE evaluation
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
