"""
app.py
------
Streamlit dashboard for the weather forecasting project.

Run:
    streamlit run app.py

Every number and chart is computed from the saved city CSV by the same code
used in model_comparison.py.
"""

import datetime as dt

import matplotlib.pyplot as plt
import streamlit as st

from model_comparison import run_all
from plots import rain_comparison_chart, temperature_days_chart, temperature_error_chart
from weather_data import CITIES, SPLIT_DATE, update_dataset

st.set_page_config(page_title="Weather Forecasting", layout="wide")
st.title("🌦️ Next-Day Weather Prediction")
st.caption("Linear Regression, KNN and Naive Bayes compared with a simple 'same as today' benchmark. "
           "Educational project; not a real forecast service.")


@st.cache_data(show_spinner="Training models...")
def cached_run(city, split_date, threshold):
    return run_all(city, split_date, threshold, download=False)


with st.sidebar:
    st.header("Settings")
    city = st.selectbox("City", list(CITIES), index=1, format_func=str.capitalize)
    split_date = st.date_input("Test period starts on", value=dt.date.fromisoformat(SPLIT_DATE)).isoformat()
    threshold = st.slider("Naive Bayes rain threshold", 0.1, 0.9, 0.5, 0.05)
    if st.button("Download latest weather data"):
        with st.spinner("Downloading..."):
            try:
                st.success(update_dataset(city))
                cached_run.clear()
            except Exception as e:
                st.error(f"Download failed: {e}")

res = cached_run(city, split_date, threshold)
temp, rain = res["temp"], res["rain"]

c1, c2, c3 = st.columns(3)
c1.metric("Test days", res["test_days"])
c2.metric("Best temperature model", temp["table"].sort_values("MAE (°C)").iloc[0]["Model"])
c3.metric("Best rain model (F1)", rain["table"].sort_values("F1", ascending=False).iloc[0]["Model"])

tab1, tab2 = st.tabs(["🌡️ Temperature", "🌧️ Rain"])
with tab1:
    st.subheader("Average mistake (lower is better)")
    st.dataframe(temp["table"].style.format({"MAE (°C)": "{:.2f}", "RMSE (°C)": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    st.pyplot(temperature_error_chart(temp["table"], city))
    st.pyplot(temperature_days_chart(temp["dates"], temp["y_true"], temp["preds"], city))
    with st.expander("Linear Regression coefficients"):
        st.dataframe(temp["coefs"].rename("coefficient").to_frame(), use_container_width=True)
with tab2:
    st.subheader("Rain tomorrow")
    st.dataframe(rain["table"].style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1"]}),
                 hide_index=True, use_container_width=True)
    st.pyplot(rain_comparison_chart(rain["table"], city, split_date))

plt.close("all")
