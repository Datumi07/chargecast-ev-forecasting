# ChargeCast report

From the repository root, use Python 3.12 and install the project dependencies with
`python -m pip install -r requirements.txt`. For the report alone,
`python -m pip install PyMuPDF==1.26.6` is sufficient.

```sh
python report/build.py
```

The command writes [report.pdf](report.pdf) and works with that file removed.
No network, raw workbooks, TeX installation or model fitting is required for this step.
To check the published research summaries separately, run
`python -m src.models.v21.research_summary --check` with the project dependencies.

## Source and scope

This is a fixed-layout Markdown edition reconstructed from the team's final PDF.
The original XeLaTeX project was unavailable. The report generation paragraph
describes the current build. The source preserves the existing line breaks.

- [report.md](report.md) contains the text runs and table fields in page order.
  Each fenced block supplies one page. Keep the number of lines per block fixed.
- [build.py](build.py) reads the 90-day validation and test errors, busy-day
  statistics and common-sample RMSE for Tables 4, 6 and 7 from the released
  [daily metrics](../reports/benchmark_v21/released/comparison/daily_feed/baseline/metrics.csv)
  and [sensitivity table](../reports/benchmark_v21/released/comparison/common_sensitivity.csv).
  The report retains other values and commentary from the final analysis.
- The layout files specify text positions, spacing, rules, equations and figure
  placement. The resource PDF has empty page streams and holds the embedded
  font subsets, links, vector charts, logo and dashboard screenshot.
  Figures are fixed publication assets. A new experiment requires updating
  the figures and commentary as well as the CSV files.
- The compiler assigns one source line to each layout slot. Edited runs must
  fit their original position and use characters in the selected font subset.
  Check the rendered PDF after editing. For a new section or a longer paragraph,
  update the matching layout too.
