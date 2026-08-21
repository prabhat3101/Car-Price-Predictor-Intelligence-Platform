import numpy as np
import pandas as pd
import pickle
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Car Value Intelligence", page_icon="🚗", layout="wide"
)

# Load data and model
model = pickle.load(open("LinearRegressionModel.pkl", "rb"))
car = pd.read_csv("Cleaned_Car_data.csv")

st.title("🚗 Car Price Predictor & Valuation Analytics")

# Streamlit Tabs
tab1, tab2 = st.tabs(["🔮 Price Prediction", "📈 5-Year Resale Forecast"])

with tab1:
  col1, col2 = st.columns(2)

  with col1:
    company = st.selectbox(
        "Select Manufacturer", sorted(car["company"].unique())
    )
    company_cars = car[car["company"] == company]["name"].unique()
    name = st.selectbox("Select Model", sorted(company_cars))
    year = st.selectbox(
        "Year of Purchase", sorted(car["year"].unique(), reverse=True)
    )

  with col2:
    fuel_type = st.selectbox("Fuel Type", car["fuel_type"].unique())
    kms_driven = st.number_input("Kilometers Driven", value=30000, step=1000)

  if st.button("Predict Valuation", use_container_width=True):
    input_data = pd.DataFrame(
        [[name, company, year, kms_driven, fuel_type]],
        columns=["name", "company", "year", "kms_driven", "fuel_type"],
    )

    pred = model.predict(input_data)[0]
    st.session_state["predicted_price"] = pred

    # Display Metrics
    st.markdown("---")
    res_col1, res_col2 = st.columns(2)
    res_col1.metric("Estimated Market Price", f"₹{round(pred, 2):,}")
    res_col2.metric(
        "Fair Value Range (±5%)",
        f"₹{round(pred * 0.95, 2):,} - ₹{round(pred * 1.05, 2):,}",
    )

with tab2:
  st.subheader("Estimated Depreciation Trend")
  if "predicted_price" in st.session_state:
    base_price = st.session_state["predicted_price"]
    current_yr = 2026

    # Simulate 8% annual depreciation rate
    years = [current_yr + i for i in range(6)]
    forecast_prices = [
        round(base_price * ((1 - 0.08) ** i), 2) for i in range(6)
    ]

    forecast_df = pd.DataFrame(
        {"Year": years, "Projected Price (₹)": forecast_prices}
    ).set_index("Year")
    st.line_chart(forecast_df)
    st.dataframe(forecast_df.T)
  else:
    st.info("Please generate a prediction in Tab 1 first to view the forecast.")