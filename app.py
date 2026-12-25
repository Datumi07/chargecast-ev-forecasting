"""ChargeCast V2.1 · historical replay using verified files only."""

from datetime import date, timedelta
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard_v21 import (
    KEYS,
    NAMES,
    ROOT,
    alert_outcome,
    daily_totals,
    describe,
    load_data,
    measures,
    signature,
)
from src.device_brief import BUSY, count_text, evaluation_notes, forecast_notes

st.set_page_config(page_title="ChargeCast · Scotland", page_icon="⚡", layout="wide")
TEAL, BLUE, AMBER = "#00776b", "#4266b1", "#ae561a"
PAGES = ["Overview", "Device Explorer", "Network Insights", "Model Comparison", "Error Analysis"]
st.html("""
<style>
.stMainBlockContainer{max-width:1480px;padding:3.8rem 3.2vw 2rem}
[data-testid=stSidebar]{min-width:min(254px,90vw);max-width:265px}
[data-testid=stSidebarUserContent]{padding-top:3.7rem}
[data-testid=stSidebar] [role=radiogroup] label{padding:5px 0}
.brand{font-size:1.6rem;font-weight:750;letter-spacing:-.7px}
.brand b{color:#7ce6cf}
.hero{background:linear-gradient(105deg,#102c46,#125565);border-radius:16px;padding:18px 23px;color:#dfedf4}
.hero h1{color:white;font-size:clamp(1.45rem,2.4vw,2rem);padding:3px 0 5px;line-height:1.16}
.hero small{font-weight:700;letter-spacing:.1em;color:#87e4d3}
.deck{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr));gap:12px}
.tile,.note,[data-testid=stVerticalBlockBorderWrapper], [data-testid=stLayoutWrapper]:has(> [data-testid=stVerticalBlock][style*="border: 1px"]){background:white;border-radius:14px}
.tile{padding:13px 15px;border:1px solid #dae5ed}
.tile span,.tile small{display:block;color:#465e75;font-size:.83rem}
.tile b{font-size:clamp(1.38rem,2.15vw,2rem);color:#102d48;font-variant-numeric:tabular-nums}
.tile:last-child{background:#e2f5f0;border-color:#bedfd9}
.tile:last-child b{color:#006b5e}
.notes{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(268px,100%),1fr));gap:12px}
.note{border-left:4px solid #00776b;padding:13px 16px;font-size:.94rem;line-height:1.45}
.note:nth-child(2){border-color:#bc631a}
.note:nth-child(3){border-color:#4266b1}
.briefing .note{padding:16px 18px;border-left:0;border-top:4px solid #00776b}
.briefing .note:nth-child(2){border-color:#4266b1}
.briefing .note:nth-child(3){border-color:#778ba0;background:#f8fafc}
.briefing.flagged .note:nth-child(3){border-color:#ae561a;background:#fff8ef}
.briefing strong{display:block;font-size:1.38rem;line-height:1.25;color:#006b60;margin:6px 0 10px}
.briefing .note:nth-child(2) strong{color:#32599d}
.briefing .note:nth-child(3) strong{color:#415970}
.briefing.flagged .note:nth-child(3) strong{color:#934510}
.note b{display:block;color:#143a56;margin-bottom:4px}
[data-testid=stMain] h3{font-size:1.1rem;padding:0 0 4px}
@media(max-width:650px){.stMainBlockContainer{padding:3.7rem 14px 2rem}
.hero{padding:14px}.tile{padding:10px}.deck{grid-template-columns:1fr 1fr}
.tile:last-child:nth-child(odd){grid-column:span 2}}
</style>""")


def cards(*items):
    body = "".join(
        f'<div class="tile"><span>{escape(k)}</span><b>{escape(v)}</b>'
        f"<small>{escape(t)}</small></div>"
        for k, v, t in items
    )
    st.html(f'<section class="deck">{body}</section>')


def notes(*items):
    body = "".join(
        f'<article class="note"><b>{escape(k)}</b>{escape(v)}</article>' for k, v in items
    )
    st.html(f'<section class="notes">{body}</section>')


def forecast_format(df, column):
    """Keep raw values for sorting. Avoid showing a near miss as exactly four."""
    values = df[column]
    if (values.round(3).eq(BUSY) & values.ne(BUSY)).any():
        return {column: st.column_config.NumberColumn(format="%.8f")}
    return {}


def export(df, name):
    st.download_button(
        "Download visible rows · CSV",
        df.to_csv(index=False, na_rep="N/A"),
        name + ".csv",
        "text/csv",
    )


def plot(chart, height=185):
    st.altair_chart(chart.properties(height=height).configure_view(stroke=None), width="stretch")


def trend(daily, day=None):
    frame = daily.set_index("Date").reindex(pd.date_range("2026-09-01", "2026-09-30", name="Date"))
    frame["Section"] = frame.Actual.isna().cumsum()
    frame = frame.reset_index().melt(
        ["Date", "Devices", "Section"], var_name="Series", value_name="Starts"
    )
    line = (
        alt.Chart(frame)
        .mark_line(point=True, strokeWidth=2.4)
        .encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b", tickCount=6)),
            y=alt.Y("Starts:Q", title=None, scale=alt.Scale(zero=False)),
            detail="Section:N",
            strokeDash=alt.StrokeDash("Series:N", legend=None),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(range=[BLUE, TEAL]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%d %b"),
                "Series:N",
                alt.Tooltip("Starts:Q", format=",.2f"),
                "Devices:Q",
            ],
        )
    )
    if day is not None:
        line += day_marker(day)
    plot(line)


def day_marker(day):
    return (
        alt.Chart(pd.DataFrame({"Date": [day]}))
        .mark_rule(color=AMBER, strokeDash=[3, 3], strokeWidth=2)
        .encode(x="Date:T")
    )


def bars(df, field="rmse", both=False):
    df = df.copy()
    df["Window"] = df.window.astype(str) + " days"
    df["Method"] = df.Method.replace({"Hurdle Ridge": "Hurdle Ridge*"})
    order = df.sort_values(field).Method.unique().tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("Method:N", sort=order, title=None, axis=alt.Axis(domain=False, ticks=False)),
        x=alt.X(
            field + ":Q", title=None, axis=None, scale=alt.Scale(domain=[0, df[field].max() * 1.35])
        ),
        tooltip=["Method:N", "Window:N", alt.Tooltip(field + ":Q", format=".4f"), "source:N"],
    )
    if both:
        base = base.encode(yOffset="Window:N")
        color = alt.Color(
            "Window:N",
            scale=alt.Scale(range=[BLUE, TEAL]),
            legend=alt.Legend(orient="top", title=None),
        )
    else:
        color = alt.condition(alt.datum.model == model, alt.value(TEAL), alt.value("#8fa9d5"))
    plot(
        base.mark_bar(cornerRadiusEnd=4).encode(color=color)
        + base.mark_text(dx=5, align="left", color="#153852", fontSize=12).encode(
            text=alt.Text(field + ":Q", format=".4f")
        ),
        300 if both else 185,
    )


def jump(target):
    st.session_state.page = target


root = ROOT / "outputs"
try:
    catalog, runs, problems, provenance = load_data(root, signature(root))
except (OSError, ValueError, KeyError, AttributeError) as exc:
    st.error(f"Benchmark unavailable. Check the released metrics and Hurdle summary. {exc}")
    st.stop()
validation = catalog.query("period == 'validation' and source == 'Released'")
best = validation.sort_values("rmse").iloc[0]
with st.sidebar:
    st.html('<div class="brand"><b>ϟ</b> ChargeCast</div>')
    st.caption("SCOTLAND   /   V2.1")
    page = st.radio("Workspace", PAGES, key="page")
    st.divider()
    model = st.selectbox(
        "Forecast method",
        list(NAMES),
        format_func=NAMES.get,
        index=list(NAMES).index(best.model),
        key="method",
    )
    w = st.radio(
        "Feature history",
        [30, 90],
        index=int(best.window == 90),
        format_func=lambda x: f"{x} days",
        horizontal=True,
        key="lookback",
    )
    st.caption("Historical replay · Simulated daily feed · No live data")
    st.caption(f"{len(runs)} of {len(NAMES) * 2} local forecasts verified")
    if not runs:
        st.caption("Published scores only · Device and network replay require local forecasts.")
    if problems:
        st.warning("Some archives failed verification.")
        with st.expander("File issues"):
            for msg in problems:
                st.write(msg)
    with st.expander("Sources & scope"):
        st.write(
            "July labels available by 1 September selected the model. August labels arrived on 2 September. September measures held-out performance. Feature history differs from training duration."
        )
        st.markdown(
            "[Release tables](https://github.com/Datumi07/chargecast-ev-forecasting/tree/main/results/benchmark_v21/released)"
        )
        if (model, w) in provenance:
            st.code(provenance[model, w][2][:12])

period = "test"
if page == "Model Comparison":
    period = st.radio(
        "Score period",
        ["test", "validation"],
        horizontal=True,
        format_func=lambda p: "September test" if p == "test" else "July validation",
    )
scores = catalog[catalog.period.eq(period)]
selected = scores[scores.window.eq(w)]
row = selected[selected.model.eq(model)].iloc[0]
raw = runs.get((model, w))
frame = raw[raw.matched].copy() if raw is not None else None
label = NAMES[model]
month = "September" if period == "test" else "July"
title = "Next-day EV charging demand" if page == "Overview" else page
st.html(
    f'<div class="hero"><small>HISTORICAL REPLAY &nbsp; / &nbsp; {month.upper()} 2026 &nbsp; / &nbsp; {label.upper()} · {w}D</small>'
    f"<h1>{title}</h1>How many charging sessions will start at each device tomorrow? "
    "This study assumes daily data delivery.</div>"
)
if model == "hurdle":
    st.caption("Hurdle Ridge is supplemental. Its original run provenance is not fully verified.")


def unavailable():
    st.info(
        "This selection needs local V2.1 predictions. Choose another method or open Model Comparison for published scores."
    )
    with st.expander("Generate the replay outside Streamlit"):
        st.code(
            "python -m src.models.v21.alignment --output outputs/integration/released\npython -m src.models.v21.hurdle --output outputs"
        )
        st.caption("Requires the frozen Git LFS data and full project dependencies.")


def comparison_text(r):
    if r.model == "mean7":
        return "Mean-7 is the reference. Compare another method with this seven-day average."
    return (
        f"{r.Method} had {abs(r.gain):.2f}% {'lower' if r.gain > 0 else 'higher'} RMSE than Mean-7 "
        f"({r.rmse:.4f} vs {r.ref:.4f}) on the same observations."
    )


def busy_text(r):
    if pd.isna(r.busy_n) or not r.busy_n:
        return "Busy-day figures are unavailable for this selection."
    return (
        f"Forecasts fell below actual starts on {round(r.busy_n * r.busy_underprediction_rate):,} of "
        f"{int(r.busy_n):,} busy device-days ({r.busy_underprediction_rate:.2%}). "
        "A missed alert requires a forecast below four starts."
    )


if page == "Overview":
    cards(
        ("Devices", f"{int(row.devices):,}", "in the matched sample"),
        ("Device-days", f"{row.n:,}", "one device on one date"),
        ("RMSE", f"{row.rmse:.4f}", "weights large misses"),
        ("MAE", f"{row.mae:.4f}", "average miss in starts"),
        ("RMSE reduction", f"{row.gain:+.2f}%", "vs Mean-7 · same window"),
    )
    left, right = st.columns([1.25, 1])
    with left.container(border=True):
        if frame is None:
            st.subheader(f"Overall vs busy-day RMSE · {w} days", anchor=False)
            errors = selected.melt(
                id_vars=["Method"],
                value_vars=["rmse", "busy_rmse"],
                var_name="Sample",
                value_name="RMSE",
            )
            errors["Sample"] = errors.Sample.map({"rmse": "All days", "busy_rmse": "Busy days"})
            plot(
                alt.Chart(errors)
                .mark_point(filled=True, size=94)
                .encode(
                    x=alt.X("RMSE:Q", scale=alt.Scale(zero=True), title=None),
                    y=alt.Y(
                        "Method:N",
                        sort=selected.sort_values("rmse").Method.tolist(),
                        title=None,
                        axis=alt.Axis(labelOverlap=False, ticks=False, domain=False),
                    ),
                    color=alt.Color(
                        "Sample:N",
                        scale=alt.Scale(range=[BLUE, AMBER]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    shape=alt.Shape("Sample:N", legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Method", "Sample", alt.Tooltip("RMSE:Q", format=".4f")],
                ),
                height=207,
            )
            st.caption(
                "Published scores · Busy means 4+ actual starts. Local predictions enable daily replay."
            )
        else:
            st.subheader("Actual vs predicted · daily starts", anchor=False)
            daily = daily_totals(frame)
            trend(daily)
            st.caption(
                f"Same devices within each date · {daily.Devices.min():,}–{daily.Devices.max():,} per day. Gaps are unscored."
            )
    with right.container(border=True):
        st.subheader(f"RMSE by method · {w} days", anchor=False)
        bars(selected)
        st.caption("Lower is better · * Supplemental result")
    st.subheader("What the results mean", anchor=False)
    coverage = (
        f"{int(row.predictions):,} forecasts for {int(row.forecast_candidate):,} candidate device-days "
        f"({row.predictions / row.forecast_candidate:.2%}). Scores cover the matched subset only."
        if pd.notna(row.predictions)
        else "The supplemental summary does not report candidate coverage."
    )
    notes(
        ("Value over recent history", comparison_text(row)),
        ("Busy days · 4+ starts", busy_text(row)),
        ("Coverage limits", coverage),
    )
    for col, target in zip(st.columns(3), PAGES[1:4]):
        col.button(target + " →", on_click=jump, args=(target,), width="stretch")
    st.caption(
        f"July validation selected {NAMES[best.model]} with {best.window}-day features. September results did not determine this choice."
    )

elif page == "Model Comparison":
    notes(
        (
            "Best on July validation",
            f"{NAMES[best.model]} · {best.window} days · RMSE {best.rmse:.4f}",
        ),
        ("Selected method", comparison_text(row)),
    )
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("RMSE · lower is better", anchor=False)
        bars(scores, both=True)
    with b.container(border=True):
        st.subheader("RMSE reduction vs Mean-7", anchor=False)
        plot(
            alt.Chart(scores)
            .mark_bar()
            .encode(
                y=alt.Y("Method:N", title=None),
                yOffset="window:N",
                x=alt.X("gain:Q", title="Change (%) · positive is better"),
                color=alt.Color(
                    "window:N",
                    legend=alt.Legend(orient="top", title="Days"),
                    scale=alt.Scale(range=[BLUE, TEAL]),
                ),
                tooltip=["Method", "window", alt.Tooltip("gain:Q", format=".2f")],
            ),
            300,
        )
    ranked = scores.sort_values("rmse")[
        ["Method", "window", "n", "rmse", "mae", "bias", "busy_rmse", "gain", "source"]
    ].copy()
    ranked.columns = [
        "Method",
        "Days",
        "Device-days",
        "RMSE",
        "MAE",
        "Bias",
        "Busy RMSE",
        "Gain %",
        "Source",
    ]
    st.caption(
        "Sort by column. Bias is forecast minus actual, with zero ideal. Missing values are unavailable. * Hurdle Ridge is supplemental."
    )
    st.dataframe(ranked.round(4), hide_index=True, width="stretch", height=460)
    export(ranked, period + "-methods")
    pair = scores[scores.model.eq(model)].set_index("window")
    notes(
        (
            "Feature history",
            f"{label} scored {pair.loc[30, 'rmse']:.4f} RMSE with 30 days and {pair.loc[90, 'rmse']:.4f} with 90. Both use all eligible published training labels.",
        ),
        (
            "Selection timeline",
            "July labels were available for selection. August labels arrived too late and serve as delayed diagnostics. September is a retrospective test.",
        ),
    )

elif page == "Error Analysis":
    if pd.isna(row.busy_n) or not row.busy_n:
        st.info("No busy-day scores are available for this selection.")
        st.stop()
    cards(
        ("Busy device-days", f"{int(row.busy_n):,}", "4+ actual starts"),
        ("Busy RMSE", f"{row.busy_rmse:.4f}", "starts per device-day"),
        ("Underestimated", f"{row.busy_underprediction_rate:.2%}", "among busy days"),
        ("Overall bias", f"{row.bias:+.4f}", "forecast minus actual"),
    )
    notes(
        ("Why busy days matter", busy_text(row)),
        (
            "Size of the miss",
            f"Busy RMSE was {row.busy_rmse / row.rmse:.2f} times overall RMSE. Allow for uncertainty when planning around high usage.",
        ),
    )
    if frame is None:
        unavailable()
    else:
        frame["Error"] = frame.y_pred - frame.y_true
        frame["Outcome"] = alert_outcome(frame)
        a, b = st.columns(2)
        with a.container(border=True):
            st.subheader("Distribution of forecast errors", anchor=False)
            plot(
                alt.Chart(frame)
                .mark_bar(color=BLUE)
                .encode(
                    x=alt.X("Error:Q", bin=alt.Bin(maxbins=45), title="Forecast − actual"),
                    y=alt.Y("count():Q", title="Device-days"),
                    tooltip=["count():Q"],
                )
            )
        with b.container(border=True):
            st.subheader("Actual vs predicted · matched rows", anchor=False)
            line = (
                alt.Chart(pd.DataFrame({"v": [0, frame[["y_true", "y_pred"]].max().max()]}))
                .mark_line(strokeDash=[4, 4], color=AMBER)
                .encode(x="v:Q", y="v:Q")
            )
            points = (
                alt.Chart(frame)
                .mark_circle(color=TEAL, opacity=0.15, size=23)
                .encode(
                    x=alt.X("y_true:Q", title="Actual starts"),
                    y=alt.Y("y_pred:Q", title="Predicted starts"),
                    tooltip=["com_id", "reported_date:T", "y_true", "y_pred"],
                )
            )
            plot(points + line)
        missed = frame.Outcome.eq("Missed").sum()
        false = frame.Outcome.eq("False alert").sum()
        notes(
            (
                "If the alert threshold is 4",
                f"{missed:,} busy cases went unflagged and {false:,} alerts were false. A busy day is known only after the counts arrive.",
            ),
            (
                "Direction of error",
                f"{frame.Error.lt(0).sum():,} forecasts fell below actual starts, {frame.Error.gt(0).sum():,} exceeded them and {frame.Error.eq(0).sum():,} were exact. Errors can cancel in the average.",
            ),
        )
    st.caption(
        "The study measures recorded session starts. Inferred zeros rely on logging assumptions. Results do not establish queue length, capacity or live availability."
    )

elif frame is None:
    unavailable()
else:
    first, last = date(2026, 9, 1), date(2026, 9, 30)
    step = timedelta(days=1)
    if "target" not in st.session_state:
        st.session_state.target = frame.reported_date.max().date()

    def move_day(by):
        st.session_state.target = max(first, min(last, st.session_state.target + by))
        st.session_state.replay_date = st.session_state.target

    def pick_day():
        st.session_state.target = st.session_state.replay_date

    if "brief_mode" not in st.session_state:
        st.session_state.brief_mode = st.session_state.get("last_mode", "Forecast")
    if "replay_date" not in st.session_state:
        st.session_state.replay_date = st.session_state.target
    day = pd.Timestamp(st.session_state.target)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.button(
            "← Previous day",
            key="back_day",
            on_click=move_day,
            args=(-step,),
            disabled=day.date() <= first,
        )
        st.date_input(
            "Forecast date",
            min_value=first,
            max_value=last,
            key="replay_date",
            on_change=pick_day,
            format="DD/MM/YYYY",
            label_visibility="collapsed",
            width=168,
        )
        st.button(
            "Next day →",
            key="forward_day",
            on_click=move_day,
            args=(step,),
            disabled=day.date() >= last,
        )
        mode = st.radio(
            "View",
            ["Forecast", "Evaluation"],
            horizontal=True,
            key="brief_mode",
            label_visibility="collapsed",
        )
    st.session_state.last_mode = mode
    forecast = mode == "Forecast"
    st.caption(
        f"Planning date · {day - step:%d %b %Y}    →    Forecast date · {day:%A, %d %b %Y}   ·   Alerts use unrounded forecasts ≥ 4."
    )
    issued = raw[raw.reported_date.eq(day)].copy()
    matched = issued[issued.matched]
    if issued.empty and (forecast or page == "Device Explorer"):
        st.info("No forecasts were issued on this date. Try the next day.")
        st.stop()
    if page == "Device Explorer":
        choices = sorted(
            {
                key
                for (_, win), archive in runs.items()
                if win == w
                for key in archive.com_id.unique()
            }
        )
        default = st.session_state.get("device")
        if default not in choices:
            default = issued.nlargest(1, "y_pred").iloc[0].com_id
        device = st.sidebar.selectbox("Device ID", choices, index=choices.index(default))
        st.session_state.device = device
        history = raw[raw.com_id.eq(device)].sort_values("reported_date")
        one = history[history.reported_date.eq(day)]
        if one.empty:
            st.info(
                f"No {label} forecast for device {device} on {day:%d %b}. "
                f"The archive covers {len(history)} September dates for this device. A gap is not a zero."
            )
            earlier = history[history.reported_date < day]
            later = history[history.reported_date > day]
            for nearest in (earlier.tail(1), later.head(1)):
                if not nearest.empty:
                    when = nearest.reported_date.iloc[0]
                    st.button(
                        f"Go to {when:%d %b}", on_click=move_day, args=(when.date() - day.date(),)
                    )
            st.stop()
        rec = one.iloc[0]
        rows = []
        baseline, source = np.nan, None
        for (m, win), archive in runs.items():
            if win != w:
                continue
            part = archive[archive.com_id.eq(device) & archive.reported_date.eq(day)]
            if part.empty:
                continue
            item = part.iloc[0]
            if m == "mean7":
                baseline, source = item.y_pred, item.get("prediction_source")
            values = {"Method": NAMES[m], "Forecast": item.y_pred}
            if not forecast:
                values.update({"Actual": item.y_true, "Error": item.y_pred - item.y_true})
            rows.append(values)
        compare = pd.DataFrame(rows)
        st.subheader(
            f"Device {device} · {day:%d %b} · {'Forecast' if forecast else 'Evaluation'}",
            anchor=False,
        )
        if forecast:
            estimates = issued.y_pred
            entries = forecast_notes(
                model,
                rec.y_pred,
                baseline,
                source,
                device=device,
                day=day,
                rank=int(estimates.gt(rec.y_pred).sum()) + 1,
                flagged=int(estimates.ge(BUSY).sum()),
                tied=estimates.eq(rec.y_pred).sum() > 1,
                total=len(issued),
            )
            body = "".join(
                f'<article class="note"><b>{escape(title)}</b>'
                f"<strong>{escape(headline)}</strong>{escape(text)}</article>"
                for title, headline, text in entries
            )
            style = "flagged" if rec.y_pred >= BUSY else "unflagged"
            st.html(f'<section class="notes briefing {style}">{body}</section>')
            st.caption(
                "A flag means at least four predicted starts. Rank is based on forecast volume for this date, method and window. It does not measure confidence."
            )
            view = history.loc[history.reported_date <= day, ["com_id", "reported_date", "y_pred"]]
        else:
            valid = pd.notna(rec.y_true)
            cards(
                ("Device", device, "Scotland"),
                ("Forecast", count_text(rec.y_pred), "starts"),
                ("Actual", f"{rec.y_true:.0f}" if valid else "N/A", "starts"),
                (
                    "Signed error",
                    f"{rec.y_pred - rec.y_true:+.2f}" if valid else "N/A",
                    "forecast − actual",
                ),
            )
            ref = "Lag-7" if model == "mean7" else "Mean-7"
            reference = compare.set_index("Method").Forecast.get(ref, np.nan)
            notes(*evaluation_notes(model, rec.y_pred, rec.y_true, rec.matched, reference))
            view = history.copy()
        a, b = st.columns([1.4, 1])
        with a.container(border=True):
            st.subheader(f"Device {device} · September starts", anchor=False)
            if forecast:
                series = (
                    view.set_index("reported_date")
                    .y_pred.reindex(pd.date_range(first, day.date(), name="Date"))
                    .reset_index()
                )
                series["Segment"] = series.y_pred.isna().cumsum()
                plot(
                    alt.Chart(series)
                    .mark_line(point=True, color=TEAL)
                    .encode(
                        x=alt.X("Date:T", axis=alt.Axis(format="%d %b")),
                        y=alt.Y("y_pred:Q", title="Forecast"),
                        detail="Segment:N",
                        tooltip=["Date:T", "y_pred"],
                    )
                    + day_marker(day)
                )
            else:
                trend(daily_totals(history.dropna(subset=["y_true"])), day)
            st.caption(
                "Dashed marker · selected day. "
                + (
                    "Forecast history through this date."
                    if forecast
                    else "Only dates with known outcomes are plotted."
                )
            )
        with b.container(border=True):
            st.subheader("Same device and date", anchor=False)
            formats = forecast_format(compare, "Forecast")
            st.dataframe(
                compare if formats else compare.round(3),
                column_config=formats,
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Hurdle Ridge is supplemental. "
                + ("" if forecast else "Error = forecast − actual.")
            )
            export(compare, f"{device}-{day:%Y%m%d}-{w}d")
        with st.expander("Daily records"):
            formats = forecast_format(view, "y_pred")
            st.dataframe(view, column_config=formats, hide_index=True)
            export(view, f"{device}-history")
    elif forecast:
        ranked = issued[["com_id", "reported_date", "y_pred"]].sort_values(
            "y_pred", ascending=False
        )
        total, flags = ranked.y_pred.sum(), ranked.y_pred.ge(4).sum()
        top = ranked.head(10)
        cards(
            ("Expected starts", f"{total:,.1f}", "across issued forecasts"),
            ("Devices", f"{len(ranked):,}", "with a forecast"),
            ("Review flags", f"{flags:,}", "4+ predicted starts"),
        )
        messages = [
            (
                "Where to start",
                f"Device {top.iloc[0].com_id} has the highest forecast at {count_text(top.iloc[0].y_pred)} starts. Check availability separately.",
            ),
            (
                "Demand concentration",
                f"The top {len(top)} account for {top.y_pred.sum() / total:.1%} of predicted starts."
                if total
                else "No positive forecast for this day.",
            ),
        ]
        if ("mean7", w) in runs and model != "mean7":
            base = runs["mean7", w]
            pair = ranked.merge(
                base.loc[base.reported_date.eq(day), KEYS + ["y_pred"]],
                on=KEYS,
                suffixes=("", "_ref"),
            )
            if pair.y_pred_ref.sum() > 0:
                messages.append(
                    (
                        "Against Mean-7",
                        f"Expected starts differ by {pair.y_pred.sum() / pair.y_pred_ref.sum() - 1:+.1%} across {len(pair):,} common devices. Mean-7 can use fallback estimates.",
                    )
                )
        notes(*messages)
        st.subheader("Top 10 devices by expected starts", anchor=False)
        formats = forecast_format(top, "y_pred")
        st.dataframe(
            top if formats else top.round(3),
            column_config=formats,
            hide_index=True,
            width="stretch",
        )
        export(top, f"top-devices-{day:%Y%m%d}")
        st.caption(
            "Forecast includes every eligible device on this date. Evaluation uses matched outcomes only."
        )
    else:
        if matched.empty:
            st.info(
                "No matched outcomes on this date. Forecasts are still available. Missing counts are unknown."
            )
        limits = st.sidebar.date_input(
            "Network analysis range", (first, last), min_value=first, max_value=last
        )
        if len(limits) != 2:
            st.info("Select the end of the analysis period.")
            st.stop()
        subset = frame[frame.reported_date.between(*map(pd.Timestamp, limits))].copy()
        if subset.empty:
            st.info("No matched rows for this period.")
            st.stop()
        stats = measures(subset)
        if not matched.empty:
            notes(
                (
                    f"{day:%d %b} · selected day",
                    f"Across {len(matched):,} matched devices, {matched.y_pred.sum():,.1f} starts were forecast and {matched.y_true.sum():,.0f} recorded. "
                    + describe(matched.y_pred.sum(), matched.y_true.sum()),
                )
            )
        st.subheader(f"Network · {limits[0]:%d %b} – {limits[1]:%d %b}", anchor=False)
        cards(
            ("Matched rows", f"{len(subset):,}", "device-days"),
            ("Zero starts", f"{subset.y_true.eq(0).mean():.1%}", "includes inferred zeros"),
            ("Busy days", f"{subset.y_true.ge(4).mean():.1%}", "4+ starts"),
            ("RMSE", f"{stats['rmse']:.4f}", f"MAE {stats['mae']:.4f}"),
        )
        daily = daily_totals(subset)
        a, b = st.columns(2)
        with a.container(border=True):
            st.subheader("Daily totals · matched devices", anchor=False)
            trend(daily, day if limits[0] <= day.date() <= limits[1] else None)
            st.caption(
                f"Coverage varies from {daily.Devices.min():,} to {daily.Devices.max():,} devices per scored day."
            )
        with b.container(border=True):
            st.subheader("Recorded starts per device-day", anchor=False)
            dist = (
                subset.y_true.clip(upper=8)
                .value_counts()
                .sort_index()
                .rename_axis("Starts")
                .reset_index(name="Device-days")
            )
            plot(
                alt.Chart(dist)
                .mark_bar(color=TEAL)
                .encode(
                    x=alt.X(
                        "Starts:O",
                        axis=alt.Axis(
                            labelAngle=0, labelExpr="datum.value == 8 ? '8+' : datum.label"
                        ),
                    ),
                    y="Device-days:Q",
                    tooltip=["Starts", "Device-days"],
                )
            )
        daily["Average"] = daily.Actual / daily.Devices
        daily["Week"] = daily.Date.dt.isocalendar().week.astype(int)
        daily["Day"] = daily.Date.dt.strftime("%a")
        st.subheader("Average starts per matched device", anchor=False)
        plot(
            alt.Chart(daily)
            .mark_rect(cornerRadius=4)
            .encode(
                x=alt.X(
                    "Day:N",
                    sort=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                    axis=alt.Axis(labelAngle=0),
                ),
                y="Week:O",
                color=alt.Color("Average:Q", scale=alt.Scale(scheme="tealblues")),
                tooltip=["Date:T", "Average", "Devices"],
            ),
            145,
        )
        peak = daily.loc[daily.Average.idxmax()]
        st.write(
            f"Highest average on {peak.Date:%d %b} · {peak.Average:.2f} starts per device. Daily coverage changes, so compare averages alongside totals."
        )
        st.dataframe(daily, hide_index=True)
        export(daily, "network-daily")
