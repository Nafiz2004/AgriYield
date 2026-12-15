
import streamlit as st

def show_charts(dataset):
    st.subheader("Visualizations")

    st.write("Production by Crop")
    crop_chart = dataset.groupby("Crop Name")["Production"].sum()
    st.bar_chart(crop_chart)

    st.write("Area vs Production")
    st.scatter_chart(dataset, x="Area", y = "Production")
