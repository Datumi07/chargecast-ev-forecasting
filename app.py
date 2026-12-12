"""Explore archived one-day-ahead predictions on the common evaluation sample."""
from html import escape
from pathlib import Path

import altair as alt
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


st.html("""
<style>
.stMainBlockContainer {max-width: 1320px; padding-top: 4rem}
[data-testid="stMetric"], .st-key-trend, .st-key-methods {
    background: white; border-radius: 16px; padding: 18px 22px;
    box-shadow: 0 3px 12px #12345408;
}
[data-testid="stMetricValue"] {font-weight: 650; font-variant-numeric: tabular-nums}
[data-testid="stMetric"] {border-top: 4px solid #7890a6}
.st-key-summary [data-testid="stColumn"]:first-child [data-testid="stMetric"] {
    border-color: #008674; color: #007465;
}
.st-key-summary [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {
    border-color: #5277ce; color: #345bb1;
}
.cc-banner {background: linear-gradient(110deg,#102943,#10465a); color:white;
    padding: 22px 26px; border-radius:18px}
.cc-banner h1 {color:white; font-size:clamp(1.55rem,3vw,2.1rem); margin:0; padding:6px 0}
.cc-banner strong {color:#83ecd4; font-size:.8rem; letter-spacing:.12em}
.cc-banner span {color:#d5e8ef}
.cc-mobile {display:none}
@media(max-width: 768px) {
    .cc-mobile {display:block; margin-top:8px; font-size:.88rem}
    .cc-banner, .st-key-trend, .st-key-methods {padding:16px}
}
</style>
""")
data = load()
models = list(NAMES.values())
with st.sidebar:
    st.header("ChargeCast", anchor=False, divider="green")
    st.caption("SCOTLAND  /  HISTORICAL REPLAY")
    with st.expander("How the models work"):
        st.markdown("""
- **LightGBM** combines decision trees to capture nonlinear patterns.
- **Ridge** fits a linear model with a penalty on large coefficients.
- **Local Poisson** estimates session counts from recent device activity and weekday patterns.
- **Seven-day mean** uses the previous week's average.
- **Same weekday last week** repeats the count from seven days earlier.
""")
    report = Path(__file__).parent / "reports/report.pdf"
    if report.is_file():
        st.download_button("Full study · PDF", report.read_bytes(), "ChargeCast.pdf",
                           "application/pdf", icon=":material/download:", width="stretch")

view = st.segmented_control("View", ["Device", "Network"], default="Device",
                            required=True, label_visibility="collapsed")
dates = pd.to_datetime(data.reported_date)
if view == "Network":
    st.html('<div class="cc-banner"><strong>CHARGECAST / SCOTLAND</strong>'
            '<h1>Network overview</h1><span>Only device-days with all five forecasts '
            'and a recorded or inferred count are included.</span></div>')
    bounds = (dates.min().date(), dates.max().date())
    period = st.date_input("Evaluation dates", bounds, min_value=bounds[0], max_value=bounds[1])
    if len(period) != 2:
        st.info("Select an end date to complete the range.")
        st.stop()
    sample = data[dates.between(*map(pd.Timestamp, period))]
    if sample.empty:
        st.info("No matched forecasts in this range.")
        st.stop()
    with st.container(key="summary"):
        a, b, c = st.columns(3)
        a.metric("Devices", f"{sample.com_id.nunique():,}")
        b.metric("Matched device-days", f"{len(sample):,}")
        c.metric("Actual starts", f"{sample.y_true.sum():,.0f}")
    with st.container(key="methods"):
        st.subheader("Forecast accuracy", anchor=False)
        st.caption("Lower is better. MAE is the average absolute error. RMSE gives larger misses more weight.")
        errors = sample[models].sub(sample.y_true, axis=0)
        scores = pd.DataFrame({"MAE": errors.abs().mean(), "RMSE": errors.pow(2).mean().pow(.5)})
        scores = scores.sort_values("MAE").rename_axis("Method")
        st.bar_chart(scores, horizontal=True, stack=False, color=["#00796b", "#5277ce"])
        st.dataframe(scores.round(4))
    with st.container(key="trend"):
        st.subheader("Busiest devices", anchor=False)
        st.caption("Top 10 by total session starts. Coverage varies by device.")
        ranking = sample.groupby("com_id").y_true.agg(["sum", "size", "mean"])
        ranking.columns = ["Starts", "Matched days", "Starts per matched day"]
        st.dataframe(ranking.nlargest(10, "Starts").round(2).rename_axis("Device ID"))
    st.stop()

with st.sidebar:
    device = st.selectbox("Device ID", data.com_id.unique())
    history = data[data.com_id == device].set_index("reported_date")
    day = st.selectbox("Target date", history.index, index=len(history)-1)
    model = st.radio("Forecast method", models)
    st.download_button("Download history · CSV", history.to_csv(), f"device-{device}.csv",
                       "text/csv", icon=":material/download:", width="stretch")
    with st.expander("About this replay"):
        st.write("Each forecast uses history through the previous day. Actual starts may be "
                 "recorded or inferred. Only days with all five forecasts and an actual "
                 "count are selectable. A site may have several devices.")

row = history.loc[day]
st.html(f"""
<div class="cc-banner">
<strong>CHARGECAST &nbsp; / &nbsp; SCOTLAND</strong>
<h1>Next-day charging sessions</h1>
<span>Historical replay &nbsp; · &nbsp; Device {escape(str(device))} &nbsp; · &nbsp;
{pd.Timestamp(day):%a, %d %b %Y}</span>
<span class="cc-mobile">Open the sidebar to change filters or download CSV.</span>
</div>
""")
with st.container(key="summary"):
    a, b, c = st.columns(3)
    a.metric(f"{model} · forecast", f"{row[model]:.2f}")
    b.metric("Actual starts", int(row.y_true), help="Recorded or inferred charging sessions.")
    c.metric("Forecast − actual", f"{row[model]-row.y_true:+.2f}",
             help="Positive values mean the forecast was too high.")

with st.container(key="trend"):
    st.subheader("Daily session starts", anchor=False)
    st.markdown(f":blue[**▰ Actual**]　 :green[**● {model}**]　 **│ Selected day**")
    chart = history[[model, "y_true"]].rename(columns={"y_true": "Actual"}).copy()
    chart.index = pd.to_datetime(chart.index)
    chart = chart.reindex(pd.date_range(dates.min(), dates.max()))
    chart["day"] = chart.index.strftime("%Y-%m-%d")
    base = alt.Chart(chart.reset_index(drop=True)).encode(
        x=alt.X("day:O", title=None, axis=alt.Axis(
            labelAngle=0, labelOverlap=True, labelExpr="slice(datum.label, 5)")),
        tooltip=[alt.Tooltip("day:O", title="Date"), "Actual:Q",
                 alt.Tooltip(f"{model}:Q", format=".3f")],
    )
    missing = base.transform_filter("!isValid(datum.Actual)").mark_rect(color="#dce3ec")
    selected = base.transform_filter(alt.datum.day == str(day)).mark_rule(
        color="#273e58", strokeDash=[4, 3])
    bars = base.mark_bar(color="#779ae2", cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        y=alt.Y("Actual:Q", title=None, axis=alt.Axis(tickMinStep=1)))
    dots = base.mark_circle(color="#00796b", size=85, opacity=1, stroke="white").encode(
        y=alt.Y(f"{model}:Q", title=None))
    st.altair_chart((missing + selected + bars + dots).properties(height=240)
                    .configure_view(stroke=None), width="stretch")
    st.caption(f"{dates.min():%d %b %Y} – {dates.max():%d %b %Y} · {len(history)} of {len(chart)} days matched. Grey bands indicate missing data.")

with st.container(key="methods"):
    st.subheader("Compare forecast methods", anchor=False)
    st.caption(f"Sorted by absolute error on {pd.Timestamp(day):%d %b}. "
               f"MAE averages absolute errors across all {len(history)} matched days for this device.")
    pred = row[models].astype(float)
    scores = pd.DataFrame({"Forecast": pred, "Absolute error": (pred-row.y_true).abs(),
                           "Period MAE": history[models].sub(history.y_true, axis=0).abs().mean()})
    scores = scores.sort_values("Absolute error", kind="stable").rename_axis("Method")
    st.dataframe(scores, column_config={
        name: st.column_config.NumberColumn(format="%.3f") for name in scores.columns
    })
st.caption("Session forecasts cannot determine live availability or waiting time.")
