"""Explore archived one-day-ahead predictions on the common evaluation sample."""
import pandas as pd
import streamlit as st
from src.compare_models import load_matched_forecasts

st.set_page_config(page_title="ChargeCast | Scotland", page_icon="⚡", layout="wide")
NAMES = {"lightgbm_fixed": "LightGBM", "ridge": "Ridge", "poisson_local90": "Local Poisson",
         "mean7": "Seven-day mean", "lag7": "Same weekday last week"}


@st.cache_data(ttl=300)
def load():
    frame, _, _ = load_matched_forecasts()
    return frame.sort_values(["com_id", "reported_date"]).rename(columns=NAMES)


st.caption("CHARGECAST   /   SCOTLAND     •     SEPTEMBER 2026")
st.title("Next-day charging sessions")
st.write("Replay a historical forecast. Each estimate uses history through the previous day.")
data = load()
with st.sidebar:
    st.header("Forecast explorer")
    device = st.selectbox("Device ID", data.com_id.unique())
    history = data[data.com_id == device].set_index("reported_date")
    day = st.selectbox("Target date", history.index, index=len(history)-1)
    model = st.radio("Forecast method", list(NAMES.values()))
    st.caption("Only dates with a recorded or inferred label and all five forecasts are listed. "
               "A device can be one of several at a site.")
row = history.loc[day]
a, b, c = st.columns(3)
a.metric(model + " · expected starts", f"{row[model]:.2f}")
b.metric("Recorded or inferred starts", int(row.y_true))
c.metric("Forecast minus actual", f"{row[model]-row.y_true:+.2f}")
st.subheader(f"Device {device}  ·  {day}")
st.caption("Daily replay across September. Blank dates are excluded from the matched evaluation.")
chart = history[[model, "y_true"]].rename(columns={"y_true": "Actual"}).copy()
chart.index = pd.to_datetime(chart.index)
chart = chart.reindex(pd.date_range("2026-09-01", "2026-09-30"))
st.bar_chart(chart, stack=False, color=["#10796E", "#435C92"], y_label="Session starts")
st.subheader("Compare methods on the selected date")
pred = row[list(NAMES.values())].astype(float)
st.dataframe(pd.DataFrame({"Forecast": pred, "Absolute error": (pred-row.y_true).abs()}).round(3))
st.download_button("Download device history", history.to_csv(), f"device-{device}.csv", "text/csv")
st.info("These estimates describe session starts. They cannot determine live availability or waiting time.")
