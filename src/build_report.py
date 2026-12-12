"""Generate the English analysis report from the comparison tables and figures."""
from io import BytesIO
from pathlib import Path
import json
import pandas as pd
from compare_models import load_matched_forecasts, report_dir
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import cm
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = report_dir()
FIG = OUT / "figures"


def sections():
    audit = json.loads((ROOT / "reports/data_quality/audit_summary.json").read_text())
    m = pd.read_csv(OUT / "comparison/metrics.csv").set_index("model")
    b = m.loc["lightgbm_fixed"]
    mean = m.loc["mean7"]
    matched, _, _ = load_matched_forecasts()
    peaks = matched.loc[matched.y_true >= 8]
    q = pd.read_csv(OUT / "poisson/metrics.csv").query("split == 'test'")
    pairs = []
    for window, group in q.groupby("history_days"):
        pair = group.set_index("training_scope")
        local, shared = pair.loc["device_specific"], pair.loc["shared"]
        pairs.append(f"With {window} days of history, local RMSE was {local.rmse:.4f} "
                     f"and shared RMSE was {shared.rmse:.4f} on {int(local.n_scored):,} paired rows.")
    yield "ChargeCast | Forecasting daily session starts", "01_input_sizes", [
        "DATA2010   /   VinUniversity   /   ChargePlace Scotland",
        "Dang Tuan Minh, Nguyen Quy Tu, Nguyen Dinh Nam Khanh, Ngo Van Thang and Bui Anh Minh",
        "An operator preparing for tomorrow needs to know which devices may see more use. "
        "We estimate the number of sessions starting on a given device on the next calendar day. "
        "A site may have several devices. Two days with equal counts can have very different queues.",
        "We ask whether forecasting models improve on recent history, whether devices benefit "
        "from sharing weekday effects, and how large the errors are on busy days.",
        "The monthly files span September 2025 through September 2026. Workbook row counts below "
        "include unvalidated rows. The large early files illustrate why counting spreadsheet rows "
        "would misrepresent charging activity.",
        f"Across {int(b.rows):,} matched September device-days, fixed LightGBM reduced RMSE by "
        f"{1-b.rmse/mean.rmse:.1%} relative to a seven-day mean. Busy days remained difficult."]
    yield "Which days can we score?", "03_label_coverage", [
        f"We retained {audit['clean_session_rows']:,} session records after removing "
        f"{audit['duplicate_copies_removed']} duplicate copies using a composite rule. "
        "Flags on energy or duration do not automatically invalidate a session start.",
        f"The monthly registry intersection contains {audit['stable_registry_ids']:,} devices. "
        f"Only {audit['stable_ids_with_sessions']:,} had matching sessions. This favors established "
        "devices and excludes openings and closures that a live service would encounter.",
        f"Of {audit['daily_rows']:,} device-days, {audit['valid_targets']:,} could be scored. "
        f"These include {audit['assumed_zero_targets']:,} inferred zeros. A day without a session "
        "is treated as zero only under the within-month logging assumption and outside masked periods.",
        "Entire silent months, uncertain date boundaries and a network gap remain unknown. "
        "The chart shows why dropping or zero-filling every blank day would change the population.",
        "Monthly coverage is known retrospectively. Even an eligible zero could reflect an outage. "
        "Live use would require an independent uptime signal and verified timestamp conventions."]
    yield "From historical counts to forecasts", "04_training_patterns", [
        "February to June 2026 defines the initial training period. July and August support validation. "
        "We replay September one day at a time. For day D, lagged counts and rolling summaries end "
        "on D minus one. Earlier September observations can enter later September forecasts.",
        "Zero is the most frequent training count. Weekday averages vary, and large counts are rare. "
        "These patterns motivate a same-weekday baseline and a smoother mean of valid observations "
        "from the previous seven calendar days.",
        "Ridge combines weekday indicators, lags and trailing means with a penalty on coefficient size. "
        "Median imputation, missing indicators and scaling are fitted on training data. Validation "
        "selected a 90-day fit and penalty 10. Negative predictions are clipped to zero.",
        "Shared LightGBM fits successive trees to reduce squared error. Its 30 days refer to feature "
        "history. The final fit uses February through August and includes a categorical device ID. "
        "The fixed models update inputs daily while keeping their fitted weights.",
        "Local Poisson instead updates its weekday effects every day. This difference in training "
        "schedule matters when interpreting the comparison."]
    yield "RQ1  |  Do the models beat recent history?", "05_model_comparison", [
        f"We join on device and date and check agreement on the observed count. "
        f"All five forecasts exist on {int(b.rows):,} of {audit['valid_targets_by_split']['test']:,} "
        "eligible rows. Missing lag-7 forecasts restrict this comparison.",
        "MAE averages absolute misses in sessions. RMSE weights large misses more heavily. "
        "Both are pooled across device-days, so devices with more valid days contribute more.",
        f"LightGBM recorded MAE {b.mae:.4f} and RMSE {b.rmse:.4f}. The seven-day mean recorded "
        f"{mean.mae:.4f} and {mean.rmse:.4f}. This represents a {1-b.mae/mean.mae:.1%} reduction "
        f"in MAE and a {1-b.rmse/mean.rmse:.1%} reduction in RMSE.",
        f"Ridge reached RMSE {m.loc['ridge','rmse']:.4f}. Local Poisson improved RMSE over the "
        "seven-day mean but its MAE was slightly higher. A model can reduce the size of large "
        "misses without improving the average absolute error.",
        "These runs compare complete pipelines. Their predictors and fit schedules differ. September "
        "results informed the final LightGBM choice, so its lead is retrospective and needs a fresh test."]
    yield "RQ2  |  Should devices share weekday effects?", "06_shared_local", [
        "A quiet device has few observations for any one weekday. Pooling can stabilize its estimate "
        "but can hide systematic differences between devices.",
        "The Poisson model multiplies a smoothed recent activity level by a weekday factor. "
        "Both variants keep a local activity level. The shared variant estimates one set of weekday "
        "factors across devices. The local variant estimates a set for each device.",
        "We refit using only the previous 30 or 90 calendar days. Validation selected smoothing "
        "strength 28 by averaging MAE across the four configurations.",
        *pairs,
        "Local effects produced a small improvement in both comparisons. Sharing supplied forecasts "
        "even when local fitting lacked valid targets. Coverage and error therefore favor different "
        "choices. The two windows have different paired samples, limiting direct comparisons."]
    yield "RQ3  |  What happens on busy days?", "07_busy_day_errors", [
        f"The training 90th percentile defines a busy day as at least four starts. "
        f"There were {int(b.busy_rows):,} such rows in the matched sample. Bias is forecast minus actual.",
        f"LightGBM had busy-day RMSE {b.busy_rmse:.4f} compared with {mean.busy_rmse:.4f} for the "
        f"seven-day mean. Its mean signed error was {b.busy_bias:.2f} sessions and it forecast "
        f"below the observed count on {b.busy_under_rate:.1%} of these days.",
        f"Lag-7 undershot less often ({m.loc['lag7','busy_under_rate']:.1%}) yet its busy-day RMSE "
        f"was {m.loc['lag7','busy_rmse']:.3f}. Frequency alone misses the severity of an error.",
        "Selecting days by their realized counts favors upward surprises. These conditional errors "
        "cannot establish overall bias or identify tomorrow's busiest devices in advance.",
        "If shortages are especially costly, a future evaluation could define the relative costs "
        "of under- and overprediction before fitting and test an upper quantile forecast."]
    yield "What the pilot can support", "08_actual_groups", [
        f"On the {int(len(peaks)):,} matched days with at least eight starts, the average "
        f"observed count reached {peaks.y_true.mean():.2f}. LightGBM predicted "
        f"{peaks.lightgbm_fixed.mean():.2f} on average. Grouping by actual outcomes highlights "
        "missed peaks. Calibration would instead group by forecast value.",
        "The Streamlit pilot lets a user select a device and date, compare five forecasts and "
        "inspect the recorded or inferred outcome. Missing dates remain blank. A fractional forecast "
        "is an expected count. It does not guarantee an available connector.",
        "For planning in this cohort, fixed LightGBM gave the smallest matched errors. Keep the "
        "seven-day mean as an inexpensive benchmark. The gain is modest and the test covers one month.",
        "A prospective evaluation should freeze the pipeline, enroll devices using information "
        "available at the forecast origin, and repeat the comparison over multiple seasons. "
        "Application in Vietnam would require local logs, coverage checks and new validation.",
        "Source: ChargePlace Scotland, Monthly Charge Point Performance, September 2025 to September "
        "2026. Workbook names and checksums are in config/input_manifest.json and reports/data_quality/ingestion_audit.csv."]


def main():
    font = "Times-Roman"
    tnr = Path("C:/Windows/Fonts/times.ttf")
    if tnr.exists():
        pdfmetrics.registerFont(TTFont("TNR", str(tnr)))
        font = "TNR"
    width, height = A4
    margin = 2.5 * cm
    span = width - 2 * margin
    pdf = Canvas(str(OUT / "report.pdf"), pagesize=A4, invariant=1)
    pdf.setTitle("ChargeCast | Historical forecast evaluation")
    md = []
    style = ParagraphStyle("body", fontName=font, fontSize=12, leading=15)
    for page, (title, stem, paragraphs) in enumerate(sections(), 1):
        pdf.setFillColorRGB(.04, .34, .32)
        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(margin, height-margin-17, title)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(margin, margin, f"CHARGECAST    /    DATA2010                                          HISTORICAL EVALUATION     •     {page:02}")
        pdf.setFillColorRGB(.08, .14, .2)
        y = height-margin-36
        md.append("## " + title)
        for i, paragraph in enumerate(paragraphs):
            if i == len(paragraphs)-2:
                image = Image.open(FIG / (stem + ".png")).convert("RGB")
                image.thumbnail((1500, 900))
                buf = BytesIO()
                image.save(buf, "JPEG", quality=89)
                h = min(233, span * image.height / image.width)
                w = h * image.width / image.height
                y -= h
                pdf.drawImage(ImageReader(buf), (width-w)/2, y, w, h)
                y -= 12
                md.append(f"![{title}](figures/{stem}.png)")
            part = Paragraph(paragraph, style)
            y -= part.wrap(span, height)[1]
            if y < margin+15:
                raise ValueError(f"Report overflow on page {page}")
            part.drawOn(pdf, margin, y)
            md.append(paragraph)
            y -= 9
        pdf.showPage()
    pdf.save()
    (OUT / "report.md").write_text("\n\n".join(md)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
