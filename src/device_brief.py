"""Device-day explanations for the September V2.1 replay.

Forecast context is built exclusively from issued predictions. Recorded counts
are passed separately, and only to the retrospective interpretation.
"""

from math import isfinite

from src.dashboard_v21 import NAMES, describe

BUSY = 4


def count_text(value):
    # Avoid rounding a non-zero forecast to zero or across the alert threshold.
    if 0 < value < 0.005:
        return "<0.005"
    if 0 < abs(value - BUSY) <= 0.005:
        return (
            f"{value:.8f}".rstrip("0").rstrip(".")
            if abs(value - BUSY) >= 1e-8
            else ("<4" if value < BUSY else ">4")
        )
    return f"{value:.2f}"


def signed_gap(gap):
    if gap == 0:
        return "0.00 starts"
    if abs(gap) < 0.005:
        return "<0.005 starts " + ("above" if gap > 0 else "below")
    return f"{gap:+,.2f} starts"


def mean7_note(model, pred, baseline, source):
    title = "Compared with Mean-7"
    if not isfinite(baseline):
        return (
            title,
            "Unavailable",
            "No Mean-7 estimate was issued for this device, date and feature window.",
        )
    origin = {
        "direct": "Mean-7 uses valid daily counts from the previous seven calendar days.",
        "device_train_mean": "Without recent counts, Mean-7 uses the device’s training average.",
        "global_train_mean": "With too little device history, Mean-7 uses the overall training average.",
    }.get(source, "The archive does not identify the source of the baseline.")
    if model == "mean7":
        return (
            "Mean-7 baseline",
            "Reference selected",
            origin + " Choose another method to compare it with Mean-7.",
        )
    gap = pred - baseline
    headline = signed_gap(gap)
    if baseline and abs(gap) >= 0.005:
        pct = 100 * gap / baseline
        if abs(pct) >= 0.05:
            headline += f" ({pct:+,.1f}%)"
    text = f"{NAMES[model]} predicts {count_text(pred)} starts and Mean-7 predicts {count_text(baseline)}. "
    if baseline == 0:
        text += "Percentage change is undefined at zero. "
    return title, headline, text + origin


def forecast_notes(model, pred, baseline, source, *, device, day, rank, flagged, tied, total):
    """Rank unrounded estimates within the same date, method and window."""
    delta = pred - BUSY
    rule = f"{NAMES[model]} predicts {count_text(pred)} starts. A busy day means at least {BUSY} starts on one device."
    if delta == 0:
        rule += " This forecast meets the threshold exactly."
    elif pred >= 2 * BUSY:
        rule += f" This forecast is {pred / BUSY:.2f} times the threshold."
    when = day.strftime("%d %b")
    if rank == 1:
        position = "is tied for the highest" if tied else "has the highest"
        context = f"Device {device} {position} predicted demand among {total:,} devices."
    else:
        position = "shares rank" if tied else "ranks"
        context = f"Device {device} {position} {rank:,} of {total:,} by predicted starts."
    share = (
        f"Forecasts for {flagged:,} of {total:,} devices ({flagged / total:.2%}) "
        f"meet the busy-day threshold of {BUSY} starts."
    )
    if pred >= BUSY:
        headline = f"{'Tied ' if tied else ''}#{rank:,} of {flagged:,} flagged"
        if rank == 1:
            priority = "is tied for first" if tied else "ranks first"
            meaning = f"This device {priority} for monitoring on {when}."
        else:
            ahead = "1 device ranks" if rank == 2 else f"{rank - 1:,} devices rank"
            meaning = f"On {when}, {ahead} ahead of this one for monitoring."
    else:
        headline = "Below threshold"
        meaning = (
            f"This device falls below that threshold and is outside the monitoring list for {when}."
        )
    detail = f"{context} {share} {meaning}"
    return [
        ("Compared with the busy threshold", signed_gap(delta), rule),
        mean7_note(model, pred, baseline, source),
        ("Monitoring Priority", headline, detail),
    ]


def evaluation_notes(model, pred, actual, matched, reference):
    if not isfinite(actual):
        return [
            (
                "Outcome unavailable",
                (
                    "There is no usable count for this device and date. "
                    "The forecast cannot be scored or classified as a correct or missed alert."
                ),
            ),
            (
                "How to read the gap",
                (
                    "Missing data gives no evidence of zero activity. "
                    "Use the arrows to inspect another date or switch to Forecast."
                ),
            ),
        ]
    label = NAMES[model]
    difference = (
        f"{label} predicted {count_text(pred)} starts and the recorded count was {actual:.0f}. "
        + describe(pred, actual)
    )
    if actual >= 4:
        if pred >= 4:
            outcome = (
                "Busy day detected",
                "Both values reached four starts. "
                + (
                    "The alert identified a busy day even though the forecast was low."
                    if pred < actual
                    else "The review flag correctly identified high usage."
                ),
            )
        else:
            outcome = (
                "Missed busy day",
                "The forecast fell below four starts. Relying on this alert alone would have left the device off the review list.",
            )
    elif pred >= 4:
        outcome = (
            "False alert",
            "The forecast triggered a review, but fewer than four starts were recorded.",
        )
    else:
        outcome = (
            "Below threshold",
            "No alert was issued and the recorded count stayed below four starts.",
        )
    if actual == 0:
        outcome = outcome[0], outcome[1] + " A zero can be inferred and cannot confirm an outage."
    ref = "Lag-7" if model == "mean7" else "Mean-7"
    if isfinite(reference):
        delta = abs(pred - actual) - abs(reference - actual)
        change = (
            f"Both methods had an absolute error of about {abs(pred - actual):.2f} starts."
            if abs(delta) < 0.005
            else f"{label} was {abs(delta):.2f} starts {'closer to' if delta < 0 else 'farther from'} the recorded count than {ref}."
        )
        comparison = f"{ref} predicted {count_text(reference)}. {change}"
    else:
        comparison = f"No {ref} forecast is available for comparison."
    comparison += (
        " This date contributes to the matched score."
        if matched
        else " This observation is outside the shared benchmark."
    )
    return [("Forecast error", difference), outcome, ("Against a baseline", comparison)]
