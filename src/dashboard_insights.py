"""Interpret the selected archive only. Never alter targets or forecasts."""
import pandas as pd

from src.dashboard_metrics import alerts


def volume_note(sample, model):
    busy = sample.y_true.ge(4)
    errors = sample[model] - sample.y_true
    total = sample.y_true.sum()
    if not total:
        return ("No recorded starts",
                f"{model} forecast {sample[model].sum():,.2f} starts. Check logging and uptime "
                "before treating inferred zeros as evidence of spare capacity.")

    def describe(gap):
        if abs(gap) < .005:
            return "matched the recorded total to two decimals"
        quantity = f"{abs(gap):,.0f}" if abs(gap) >= 100 else f"{abs(gap):.2f}"
        return f"was {quantity} starts {'above' if gap > 0 else 'below'} the recorded total"

    net = errors.sum()
    line = f"Across the selection, {model} {describe(net)} ({net / total:+.1%})."
    high, low = errors[busy].sum(), errors[~busy].sum()
    if busy.any() and (~busy).any():
        title = "Why the totals can be misleading" if high * low < 0 else "Network volume"
        return title, (f"{line} On busy device-days (4+ starts), it {describe(high)}. "
                       f"On other days it {describe(low)}. "
                       "Check individual alerts before deciding which devices to inspect.")
    return "Network volume", line + " Compare individual devices to locate forecast errors."


def review_notes(sample, model, scores):
    ref = "Seven-day mean" if model != "Seven-day mean" else "Same weekday last week"
    rmse = scores.loc[model, "RMSE"]
    base = scores.loc[ref, "RMSE"]
    result = f"RMSE was {rmse:.3f} for {model} and {base:.3f} for {ref}."
    if base and abs(rmse - base) >= .0005:
        result += (f" {model} had {abs(rmse / base - 1):.1%} "
                   f"{'lower' if rmse < base else 'higher'} error on this measure.")
    yield "Which method limits large misses?", (result + " Use RMSE when large misses matter most. "
                                                 + model_note(sample, model))

    busy = sample[sample.y_true >= 4]
    if busy.empty:
        yield "Busy days", "No busy days to assess. Widen the date range before choosing an alert rule."
        return
    missed = busy[busy[model] < 4]
    yield "How reliable is a busy-day warning?", (
        f"On {len(busy):,} busy device-days, {model} predicted {busy[model].mean():.2f} starts "
        f"on average against {busy.y_true.mean():.2f} recorded. "
        f"{(busy[model] < busy.y_true).mean():.1%} of forecasts were too low. "
        f"At a cutoff of 4, {len(missed):,} busy device-days received no alert "
        f"({len(missed) / len(busy):.1%}). A low forecast can still trigger an alert if it reaches 4.")
    (hits, false, _, _), _ = alerts(sample, model, 4)
    (new_hits, new_false, _, _), _ = alerts(sample, model, 3)
    yield "What would a lower cutoff cost?", (
        f"Moving from 4 to 3 predicted starts would add {new_hits + new_false - hits - false:,} "
        f"alerts to review. That includes {new_hits - hits:,} more busy device-days detected "
        f"and {new_false - false:,} extra false alarms. "
        "Use Busy days to test other cutoffs against available review time. "
        "The definition of a busy day stays at 4 actual starts.")
    repeated = missed.groupby("com_id").size().sort_values(ascending=False)
    repeated = repeated[repeated >= 2]
    if not repeated.empty:
        device = repeated.index[0]
        history = sample[sample.com_id == device]
        yield "Which devices warrant a closer look?", (
            f"{len(repeated):,} devices had at least two missed busy days. "
            f"Start with device {device}. Of its {len(history)} scored days, "
            f"{history.y_true.ge(4).sum()} were busy and {repeated.iloc[0]} went unflagged "
            "at a cutoff of 4. Open Devices to inspect the dates. "
            "Session counts alone cannot establish queues or a need for more chargers.")


def network_notes(sample, model):
    busy = sample.y_true.ge(4)
    if busy.any():
        subset = sample.loc[busy]
        share = subset.y_true.sum() / sample.y_true.sum()
        concentration = (
            f"Devices reached 4+ starts on {busy.mean():.1%} of device-days. "
            f"These accounted for {share:.1%} of all starts."
        )
    else:
        concentration = ("No matched device-day reached four starts. "
                         "Choose a wider range to evaluate busy days.")
    daily = sample.groupby("reported_date").agg(
        actual=("y_true", "mean"), devices=("com_id", "size"), predicted=(model, "mean"))
    date = daily.actual.idxmax()
    row = daily.loc[date]
    label = "Peak daily average" if len(daily) > 1 else "Daily average"
    peak = (f"{label} · {pd.Timestamp(date):%d %b} · {row.actual:.2f} actual vs "
            f"{row.predicted:.2f} forecast across {row.devices:,.0f} devices.")
    return concentration, peak


def device_note(history, model, day):
    row = history.loc[day]
    gap = row[model] - row.y_true
    direction = ("matched the count" if abs(gap) < .005 else
                 f"was {abs(gap):.2f} starts {'above' if gap > 0 else 'below'} the count")
    result = f"On {pd.Timestamp(day):%d %b}, {model} {direction}."
    if row.y_true == 0:
        result += " A zero is inferred from missing session records. Device uptime is unknown."
    if len(history) == 1:
        return result + " Select a longer range to check whether the error recurs."
    active = history.loc[history.y_true.ge(4)]
    if active.empty:
        return result + f" None of the {len(history)} matched days reached four starts."
    misses = int((active[model] < 4).sum())
    return (result + f" Over the selected period, the device reached four starts on "
            f"{len(active)} of {len(history)} matched days. A four-start alert would have "
            f"missed {misses} of those {len(active)} days.")


def model_note(sample, model):
    ref = "Seven-day mean" if model != "Seven-day mean" else "Same weekday last week"
    error = (sample[model] - sample.y_true).abs()
    baseline = (sample[ref] - sample.y_true).abs()
    mae, reference = error.mean(), baseline.mean()
    comparison = f"The average absolute miss was {mae:.3f} starts per device-day for {model} versus {reference:.3f} for {ref}."
    if reference and abs(mae - reference) >= .0005:
        comparison += (f" {model} had {abs(mae / reference - 1):.1%} "
                       f"{'higher' if mae > reference else 'lower'} MAE.")
    by_device = (error - baseline).groupby(sample.com_id).mean()
    wins = int((by_device < -1e-9).sum())
    ties = int((by_device.abs() <= 1e-9).sum())
    return (f"{comparison} {model} had lower error on {wins:,} of {len(by_device):,} devices "
            f"({ties:,} tied). Check device-level results before adopting one method network-wide.")


def alert_note(sample, model, cutoff):
    (tp, fp, fn, _), _metrics = alerts(sample, model, cutoff)
    if tp + fn == 0:
        return (f"No busy device-days in this sample. All {fp:,} alerts were false. "
                "Widen the date range to assess detection.")
    if cutoff == 4:
        return (f"At four starts, {model} missed {fn:,} of {tp+fn:,} busy device-days "
                f"and raised {fp:,} false alerts. Lower the cutoff to see how many "
                "additional cases you could catch and how many extra alerts need review.")
    (base_tp, base_fp, _, _), _metrics = alerts(sample, model, 4)
    if (tp, fp) == (base_tp, base_fp):
        return "This cutoff produces the same alerts as four starts on the selected dates."
    lower = cutoff < 4
    return (f"Compared with a cutoff of 4, {cutoff:.1f} would flag "
            f"{abs(tp-base_tp):,} {'more' if lower else 'fewer'} busy device-days and generate "
            f"{abs(fp-base_fp):,} {'more' if lower else 'fewer'} false alerts. "
            "Choose a cutoff based on the cost of a missed peak and the time needed to check each alert.")
