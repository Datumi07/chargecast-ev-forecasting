"""Explore archived one-day-ahead predictions on the common evaluation sample."""
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from src.dashboard_metrics import alerts, compare, precision_recall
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
[data-testid="stVerticalBlockBorderWrapper"] {background: white; border-radius: 15px}
</style>
""")

data = load()
models = list(NAMES.values())
calendar = pd.to_datetime(data.reported_date)
bounds = (calendar.min().date(), calendar.max().date())

with st.sidebar:
    st.header("⚡ ChargeCast", anchor=False)
    st.caption("SCOTLAND  /  HISTORICAL REPLAY")
    view = st.radio("Workspace", ["Overview", "Devices", "Models", "Busy days"])
    st.divider()
    mode = st.selectbox("Time filter", ["Full period", "Single day", "Custom range"])
    if mode == "Single day":
        selected = st.date_input("Evaluation day", bounds[0], min_value=bounds[0], max_value=bounds[1])
        period = (selected, selected)
    elif mode == "Custom range":
        period = st.date_input("Evaluation dates", bounds, min_value=bounds[0], max_value=bounds[1])
        if len(period) != 2:
            st.info("Select an end date to complete the range.")
            st.stop()
    else:
        period = bounds
    model = st.selectbox("Forecast method", models)
    with st.expander("How the models work"):
        st.write("LightGBM uses decision trees. Ridge fits a regularized linear model. "
                 "Poisson uses recent activity and weekday effects. The baselines use "
                 "the last seven days or the same weekday one week earlier.")
    report = Path(__file__).parent / "reports/report.pdf"
    if report.is_file():
        st.download_button("Full study · PDF", report.read_bytes(), "ChargeCast.pdf",
                           "application/pdf", icon=":material/download:", width="stretch")

sample = data[calendar.between(*map(pd.Timestamp, period))]
if sample.empty:
    st.info("No matched forecasts for these dates. Choose a different day or range.")
    st.stop()

if view != "Devices":
    st.sidebar.download_button("Download sample · CSV", sample.to_csv(index=False),
                               "chargecast.csv", "text/csv", width="stretch")
    title = {"Overview": "Network overview", "Models": "Model performance",
             "Busy days": "Busy day analysis"}[view]
    st.html(f'<div class="cc-banner"><strong>CHARGECAST / SCOTLAND</strong>'
            f'<h1>{title}</h1><span>{period[0]:%d %b} – {period[1]:%d %b %Y} · '
            f'{model} · {len(sample):,} matched device-days</span></div>')
    st.caption("Historical replay · All five methods share the same device-days. "
               "Counts include inferred zeros. Coverage varies by date.")

scores = compare(sample, models)
if view == "Overview":
    with st.container(key="summary"):
        a, b, c, d = st.columns(4)
        a.metric("Devices", f"{sample.com_id.nunique():,}")
        b.metric("Session starts", f"{sample.y_true.sum():,.0f}")
        c.metric("MAE", f"{scores.loc[model, 'MAE']:.3f}")
        d.metric("RMSE", f"{scores.loc[model, 'RMSE']:.3f}")

    left, right = st.columns([2, 1])
    with left.container(border=True):
        st.subheader("Daily charging sessions", anchor=False)
        daily = sample.groupby("reported_date").agg(
            Actual=("y_true", "sum"), Forecast=(model, "sum"), Devices=("com_id", "size"))
        daily.index = pd.to_datetime(daily.index)
        daily = daily.reindex(pd.date_range(*period)).rename_axis("Date").reset_index()
        daily["segment"] = daily.Actual.isna().cumsum()
        long = daily.melt(["Date", "Devices", "segment"], var_name="Series", value_name="Starts")
        chart = alt.Chart(long).encode(
            y=alt.Y("Starts:Q", title="Sessions"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Forecast"],
                            range=["#5277ce", "#008675"]), legend=alt.Legend(orient="top")),
            tooltip=["Date:T", "Series:N", "Starts:Q", "Devices:Q"])
        if len(daily) == 1:
            chart = chart.mark_bar(size=65).encode(x=alt.X("Series:N", title=None))
        else:
            chart = chart.mark_line(point=True).encode(
                x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b")),
                detail="segment:N", strokeDash=alt.StrokeDash("Series:N", legend=None))
        st.altair_chart(chart.properties(height=220), width="stretch")
        st.caption(f"{daily.Actual.count()} of {len(daily)} days matched. Gaps are unscored.")
    with right.container(border=True):
        st.subheader("Usage distribution", anchor=False)
        labels = ["0 starts", "1 start", "2–3 starts", "4+ starts"]
        counts = pd.cut(sample.y_true, [-1, 0, 1, 3, float("inf")], labels=labels)
        dist = counts.value_counts(sort=False).rename_axis("Usage").reset_index(name="Rows")
        dist["Share"] = dist.Rows / len(sample)
        ring = alt.Chart(dist).mark_arc(innerRadius=52).encode(
            theta="Rows:Q", color=alt.Color("Usage:N", scale=alt.Scale(domain=labels,
            range=["#afc5d9", "#5277ce", "#008675", "#d68a23"]),
            legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["Usage:N", "Rows:Q", alt.Tooltip("Share:Q", format=".1%")])
        st.altair_chart(ring.properties(height=200), width="stretch")
        st.caption(f"{sample.y_true.ge(4).mean():.1%} of device-days had 4+ starts.")
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Model comparison", anchor=False)
        st.dataframe(scores[["MAE", "RMSE"]].round(4))
    with right.container(border=True):
        st.subheader("Busiest devices", anchor=False)
        ranking = sample.groupby("com_id").y_true.agg(["sum", "size", "mean"])
        ranking.columns = ["Starts", "Matched days", "Starts per matched day"]
        st.dataframe(ranking.nlargest(10, "Starts").round(2).rename_axis("Device ID"))
    st.stop()

if view == "Models":
    with st.container(border=True):
        st.subheader("Errors by method", anchor=False)
        st.caption("Lower MAE and RMSE are better. Bias is forecast minus actual. "
                   "Busy RMSE uses only device-days with at least four starts.")
        st.dataframe(scores.round(4), width="stretch")
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Mean absolute error", anchor=False)
        st.bar_chart(scores["MAE"], horizontal=True, color="#008675")
    with right.container(border=True):
        st.subheader("Forecast errors", anchor=False)
        err = (sample[model] - sample.y_true).to_frame("Error")
        hist = alt.Chart(err).mark_bar(color="#5277ce").encode(
            x=alt.X("Error:Q", bin=alt.Bin(maxbins=30), title="Forecast − actual"),
            y=alt.Y("count():Q", title="Device-days"), tooltip=["count():Q"])
        st.altair_chart(hist.properties(height=270), width="stretch")
    st.stop()

if view == "Busy days":
    with st.container(border=True):
        st.subheader("Alert threshold", anchor=False)
        st.caption("A busy day always means at least 4 actual starts. "
                   "Move the slider to explore alert decisions on this sample.")
        cutoff = st.slider("Alert when predicted starts reach", 1.0, 5.0, 4.0, .1)
    (tp, fp, fn, tn), metrics = alerts(sample, model, cutoff)
    for col, (name, value) in zip(st.columns(4), metrics.items()):
        col.metric(name, f"{value:.2%}" if value is not None else "—")
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Confusion matrix", anchor=False)
        st.dataframe(pd.DataFrame([[tp, fp], [fn, tn]], columns=["Actual busy", "Actual normal"],
                                  index=["Alert", "No alert"]), width="stretch")
        st.write(f"Detected **{tp:,} of {tp+fn:,}** busy device-days. "
                 f"**{fp:,}** false alerts and **{fn:,}** missed busy days.")
        st.caption("Precision measures correct alerts. Recall measures busy days detected. "
                   "F2 gives recall more weight. A dash means the ratio is undefined.")
    with right.container(border=True):
        st.subheader("Precision vs recall", anchor=False)
        curve = precision_recall(sample, model)
        if curve.empty:
            st.info("No busy days in this period.")
        else:
            # Keep the highest cutoff per recall bin for a compact chart.
            curve = curve.drop_duplicates("Recall").copy()
            curve = curve.loc[~curve.Recall.round(3).duplicated()]
            def axes(frame):
                return alt.Chart(frame).encode(**{
                    axis: constructor(name+":Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"))
                    for axis, constructor, name in [("x", alt.X, "Recall"), ("y", alt.Y, "Precision")]})
            line = axes(curve).mark_line(color="#008675")
            if metrics["Precision"] is not None:
                line += axes(pd.DataFrame([metrics])).mark_circle(size=130, color="#d68a23")
            st.altair_chart(line.properties(height=220), width="stretch")
    st.stop()

with st.sidebar:
    device = st.selectbox("Device ID", sample.com_id.unique())
    history = sample[sample.com_id == device].set_index("reported_date")
    day = st.selectbox("Target date", history.index, index=len(history)-1)
    st.download_button("Download history · CSV", history.to_csv(), f"device-{device}.csv",
                       "text/csv", icon=":material/download:", width="stretch")
dates = pd.Series(pd.to_datetime(period))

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
    limit = alt.Chart(pd.DataFrame({"limit": [4]})).mark_rule(color="#d68a23", strokeDash=[6, 4]).encode(y="limit:Q")
    st.altair_chart((missing + selected + bars + dots + limit).properties(height=240)
                    .configure_view(stroke=None), width="stretch")
    st.caption(f"{dates.min():%d %b %Y} – {dates.max():%d %b %Y} · {len(history)} of {len(chart)} days matched. Grey bands indicate unmatched dates. Orange marks four starts.")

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
with st.container(border=True):
    st.subheader("Weekday pattern", anchor=False)
    st.caption("Mean actual starts in the selected period, including days after the selected date.")
    weekday = pd.to_datetime(history.index).day_name()
    avg = history.y_true.groupby(weekday).mean().rename("Starts").rename_axis("Weekday").reset_index()
    st.altair_chart(alt.Chart(avg).mark_bar(color="#008675").encode(
        x=alt.X("Weekday:N", sort=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]),
        y="Starts:Q", tooltip=["Weekday:N","Starts:Q"]).properties(height=160), width="stretch")
st.caption("Session forecasts cannot determine live availability or waiting time.")
