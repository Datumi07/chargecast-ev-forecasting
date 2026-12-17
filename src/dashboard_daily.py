"""Daily replay on the project's archived cohort and seven-day baseline."""
from datetime import timedelta
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard_metrics import alerts, compare

MEAN = "Seven-day mean"


@st.cache_data
def panel():
    path = Path(__file__).resolve().parents[1] / "data/processed/daily_panel.csv.gz"
    daily = pd.read_csv(path, dtype={"com_id": str}, parse_dates=["reported_date"],
                        usecols=["reported_date", "com_id", "sessions_target",
                                 "target_valid", "recommended_period"])
    valid = daily[daily.target_valid & daily.recommended_period]
    return valid.pivot(index="reported_date", columns="com_id", values="sessions_target")


def planning_inputs(data, day, model):
    dates = pd.to_datetime(data.reported_date)
    columns = list(dict.fromkeys(["com_id", model, MEAN]))
    today = data.loc[dates.eq(day), columns].set_index("com_id")
    prior = data.loc[dates.lt(day), ["reported_date", "y_true", model]]
    return today, prior


def priority(today, model):
    table = pd.DataFrame({"Forecast": today[model], "7-day mean": today[MEAN]})
    table["Change"] = table.Forecast - table["7-day mean"]
    table["Alert"] = table.Forecast.ge(4).map({True: "Review", False: "Below 4"})
    return table.sort_values(["Forecast", "Change"], ascending=False).rename_axis("Device ID")


def planning_day(bounds, preview):
    step = timedelta(days=1)
    first, last = (date - step for date in bounds)
    key = "planning_day"
    if key not in st.session_state:
        st.session_state[key] = last if preview else first

    def move(delta):
        st.session_state[key] += delta

    st.markdown("**Planning date** · Choose a day to see the next day’s forecast.")
    left, center, right = st.columns([1, 1.5, 1])
    left.button("← Previous day", on_click=move, args=(-step,),
                disabled=st.session_state[key] <= first, width="stretch")
    date = center.date_input("Planning date", min_value=first, max_value=last,
                             key=key, label_visibility="collapsed", format="DD/MM/YYYY")
    right.button("Next day →", on_click=move, args=(step,),
                 disabled=date >= last, width="stretch")
    return date + step


def briefing(table, prior, model):
    total, baseline = table.Forecast.sum(), table["7-day mean"].sum()
    change = f"{total / baseline - 1:+.1%}" if baseline else "No baseline"
    top = table.head((len(table) + 9) // 10)
    share = f"{top.Forecast.sum()/total:.1%}" if total else "—"
    flagged = int(table.Forecast.ge(4).sum())
    (tp, fp, fn, _), _ = alerts(prior, model, 4)
    recall = f"{tp/(tp+fn):.1%}" if tp+fn else "No history"
    track = (f"Over {prior.reported_date.nunique()} earlier scored dates, {model} alerts caught "
             f"{tp:,} of {tp+fn:,} busy cases. Also check devices with high recent use."
             if tp+fn else "No earlier busy cases in this replay. Check recent usage alongside alerts.")
    action = (f"Check availability first at device {table.index[0]} "
              f"({table.Forecast.iloc[0]:.2f} expected starts). Use Alerts only below for the full list."
              if flagged else "No device reaches four forecast starts. Review recent usage for possible misses.")
    rising = table.loc[table.Change.idxmax()]
    shift = (f" Device {rising.name} has the largest rise (+{rising.Change:.2f})."
             if rising.Change > .005 else "")
    cards = [
        ("Demand outlook", change, "vs recent average",
         f"Expect {total:,.0f} charging sessions across the same devices, compared with "
         f"{baseline:,.0f} per day over the prior week.{shift}"),
        ("Demand concentration", share, "of expected starts",
         f"The busiest {len(top):,} devices by forecast (about 10% of the network) account for "
         "this share. Review them first if monitoring time is limited."),
        ("Past alert reliability", recall, "of busy cases detected", track),
        ("Recommended action", f"{flagged:,}", "devices flagged", action),
    ]
    st.subheader("Key insights & recommended actions", anchor=False)
    st.caption("A busy day means four or more charging sessions on one device. "
               "Alerts flag devices forecast to reach that threshold.")
    html = "".join(
        f'<article><h3>{escape(label)}</h3><div><b>{escape(value)}</b> {escape(unit)}</div>'
        f'<p>{escape(note)}</p></article>' for label, value, unit, note in cards)
    st.html("""
    <style>
    .brief {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:14px}
    .brief article {background:white;border:1px solid #d6e2ed;border-radius:14px;
        padding:15px 20px;color:#223e54;border-top:4px solid var(--ink);--ink:#007367}
    .brief article:nth-child(2){--ink:#365eb0}
    .brief article:nth-child(3){--ink:#965211}
    .brief article:last-child{background:#e5f6f2}
    .brief h3 {font-size:1.07rem;padding:0;margin:0;color:#112e46}
    .brief b {font-size:1.65rem;color:var(--ink);margin-right:6px}
    .brief p {font-size:.96rem;line-height:1.45;margin:4px 0 0}
    </style>""" + f'<section class="brief">{html}</section>')


def charts(history, table, actual=None):
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Starts per device", anchor=False)
        trend = history.mean(axis=1).rename("Starts").reset_index()
        trend.columns = ["Date", "Starts"]
        trend["Date"] = trend.Date.dt.strftime("%d %b")
        trend["Source"] = "History"
        trend.loc[len(trend)] = ["Forecast", table.Forecast.mean(), "Forecast"]
        if actual is not None:
            trend.loc[len(trend)] = ["Actual", actual.mean(), "Actual"]
        bars = alt.Chart(trend).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Date:N", sort=None, title=None, axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("Starts:Q", title=None),
            color=alt.Color("Source:N", legend=None, scale=alt.Scale(
                domain=["History", "Forecast", "Actual"], range=["#9bb4ce", "#008675", "#5277ce"])),
            tooltip=["Date:N", alt.Tooltip("Starts:Q", format=".2f")])
        st.altair_chart(bars.properties(height=170), width="stretch")
        counts = history.count()
        st.caption(f"Each device has {counts.min()}–{counts.max()} valid days in the prior week."
                   if counts.min() != counts.max() else
                   f"Each device has {counts.min()} valid days in the prior week. Missing dates stay blank.")
    with right.container(border=True):
        st.subheader("Devices by forecast", anchor=False)
        groups = ["Below 1", "1 to <2", "2 to <4", "4+"]
        bins = pd.cut(table.Forecast, [-float("inf"), 1, 2, 4, float("inf")],
                      right=False, labels=groups)
        dist = bins.value_counts(sort=False).rename_axis("Starts").reset_index(name="Devices")
        base = alt.Chart(dist).encode(
            y=alt.Y("Starts:N", sort=groups, title=None),
            x=alt.X("Devices:Q", axis=None, scale=alt.Scale(domain=[0, dist.Devices.max()*1.2])))
        bars = base.mark_bar(size=22).encode(color=alt.condition(
            alt.datum.Starts == "4+", alt.value("#b76512"), alt.value("#5277ce")))
        labels = base.mark_text(align="left", dx=5, color="#14334c").encode(text="Devices:Q")
        st.altair_chart((bars + labels).properties(height=170), width="stretch")
        st.caption("Four starts is the study’s busy threshold. It does not measure capacity.")


def render_daily(data, day, model, models, insight):
    day = pd.Timestamp(day)
    today, prior = planning_inputs(data, day, model)
    table = priority(today, model)
    history = panel().reindex(index=pd.date_range(end=day-pd.Timedelta(days=1), periods=7),
                              columns=today.index)
    mode = st.radio("Daily briefing", ["Forecast", "Evaluation"], horizontal=True,
                    label_visibility="collapsed", key="daily_mode")
    label = "Tomorrow’s forecast" if mode == "Forecast" else "Actual results"
    st.html(f'<div class="cc-banner"><strong>CHARGECAST / DAILY OPERATIONS</strong>'
            f'<h1>{label} · {day:%a, %d %b %Y}</h1><span>{model} · {len(today):,} devices · '
            'Historical replay</span></div>')
    total = table.Forecast.sum()
    actual = None
    if mode == "Forecast":
        briefing(table, prior, model)
        heading = "Priority devices"
    else:
        flagged = table.Forecast.ge(4)
        sample = data.loc[pd.to_datetime(data.reported_date).eq(day)]
        actual = sample.set_index("com_id").y_true.reindex(table.index)
        (tp, fp, fn, _), _ = alerts(sample, model, 4)
        metrics = [("Actual starts", f"{actual.sum():,.0f}"), ("Forecast − actual", f"{total-actual.sum():+,.1f}"),
                   ("Busy detected", f"{tp} / {tp+fn}"), ("False alerts", str(fp))]
        table["Actual"] = actual
        table["Shortfall"] = actual - table.Forecast
        table["Outcome"] = "No alert needed"
        table.loc[flagged, "Outcome"] = "False alert"
        table.loc[actual.ge(4), "Outcome"] = "Missed"
        table.loc[flagged & actual.ge(4), "Outcome"] = "Detected"
        table = table.sort_values("Shortfall", ascending=False)
        title = "Alert review"
        message = (f"{model} forecast {total:,.0f} starts. {fn} busy devices went unflagged. "
                   f"Of {tp+fp} alerts, {tp} correctly identified busy devices. ")
        if table.Shortfall.iloc[0] > .005:
            message += (f"Review device {table.index[0]} first. It recorded {table.Actual.iloc[0]:.0f} "
                        f"starts against {table.Forecast.iloc[0]:.2f} predicted.")
        scores = compare(sample, models)
        ref = MEAN if model != MEAN else "Same weekday last week"
        delta = scores.loc[model, "MAE"] - scores.loc[ref, "MAE"]
        result = ("The average errors were similar." if abs(delta) < .0005 else
                  f"{model} had {abs(delta):.3f} {'more' if delta > 0 else 'less'} absolute error per device.")
        detail = (f"Average miss in starts per device · {model} {scores.loc[model, 'MAE']:.3f} "
                  f"vs {ref} {scores.loc[ref, 'MAE']:.3f}. {result} Compare more dates before changing methods.")
        heading = "Forecast errors by device"
        with st.container(key="summary"):
            for col, (name, value) in zip(st.columns(4), metrics):
                col.metric(name, value)
        insight(title, message)
        st.write(detail)
    charts(history, table, actual)
    st.subheader(heading, anchor=False)
    options = (["Highest forecast", "Largest increase", "Alerts only"] if actual is None else
               ["All devices", "Missed", "False alert", "Detected"])
    choice = st.selectbox("Review list", options, label_visibility="collapsed")
    if choice == "Largest increase":
        table = table.sort_values("Change", ascending=False)
    elif choice == "Alerts only":
        table = table[table.Forecast >= 4]
    elif actual is not None and choice != "All devices":
        table = table[table.Outcome == choice]
    st.caption("Change compares the forecast with the device’s mean over valid days in the prior week. "
               "Alerts use unrounded forecasts of at least four starts.")
    if table.empty:
        st.info("No devices meet this filter.")
    else:
        st.dataframe(table.round(2), width="stretch", height=320)
        st.download_button("Download review list · CSV", table.to_csv(), f"{mode}-{day:%Y%m%d}.csv")
    st.caption("Retrospective sample shared by all five methods. Inferred zeros are included. "
               "Counts measure session starts. Live availability, queues and power demand are unknown.")
