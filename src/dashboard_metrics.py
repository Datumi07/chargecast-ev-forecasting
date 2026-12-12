"""Dashboard calculations on matched device-days only."""
import pandas as pd


def compare(sample, models):
    errors = sample[models].sub(sample.y_true, axis=0)
    busy = errors[sample.y_true >= 4]
    return pd.DataFrame({
        "MAE": errors.abs().mean(),
        "RMSE": errors.pow(2).mean().pow(.5),
        "Bias": errors.mean(),
        "Busy RMSE": busy.pow(2).mean().pow(.5),
    }).sort_values("MAE").rename_axis("Method")


def alerts(sample, model, cutoff):
    actual = sample.y_true >= 4
    alarm = sample[model] >= cutoff
    tp = int((actual & alarm).sum())
    fp = int((~actual & alarm).sum())
    fn = int((actual & ~alarm).sum())
    tn = len(sample) - tp - fp - fn

    def ratio(n, d):
        return n / d if d else None

    return (tp, fp, fn, tn), {
        "Precision": ratio(tp, tp + fp),
        "Recall": ratio(tp, tp + fn),
        "F1": ratio(2 * tp, 2 * tp + fp + fn),
        "F2": ratio(5 * tp, 5 * tp + fp + 4 * fn),
    }


def precision_recall(sample, model):
    # Evaluate tied predictions together so cutoffs match the slider.
    grouped = (sample.y_true.ge(4).groupby(sample[model]).agg(["sum", "size"])
               .sort_index(ascending=False).cumsum())
    if not grouped["sum"].iloc[-1]:
        return pd.DataFrame()
    return pd.DataFrame({
        "Recall": grouped["sum"] / grouped["sum"].iloc[-1],
        "Precision": grouped["sum"] / grouped["size"],
    }).rename_axis("Cutoff").reset_index()
