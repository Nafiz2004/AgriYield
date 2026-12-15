
## IMPORTANT LIBRIES
import streamlit as st
import pandas as pd
from data_prediction import predictor
from data_visualizations import show_charts

st.title("Welcome to Agriculture Production Prediction Page!")
uploaded_file = st.file_uploader("Drop your CSV or Excel Dataset here!", type = ["csv", "xlsx"])

## TAKE FILE FROM USER
if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        user_dataset = pd.read_csv(uploaded_file)
    else:
        user_dataset = pd.read_excel(uploaded_file)

    if st.button("Predict"):
        predictions = predictor(user_dataset)

        result_dataset = user_dataset.copy()
        result_dataset["Production"] = predictions

        st.subheader("Predictions")
        st.dataframe(result_dataset)
        show_charts(result_dataset)

        csv_file = result_dataset.to_csv(index = False)
        st.download_button("Download", csv_file, "predictions.csv")
