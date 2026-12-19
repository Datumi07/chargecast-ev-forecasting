# Forecast archives and current results

Use [released/](released/) for the publication-aware comparison. The [decision table](released/analysis/decision_table.csv) ranks configurations by published validation RMSE. [Research findings](released/analysis/research_findings.md) cover the three research questions.

## Historical exports

The lag7, mean7, ridge, lightgbm and comparison directories alongside released/ contain earlier summaries. Those runs included August labels that arrived after the September 1 selection cutoff. Their 16 compressed prediction files remain available in [the original snapshot](https://github.com/Datumi07/chargecast-ev-forecasting/tree/faf965d641c1683a78fa7eeb510acaf64a5c0455/reports/benchmark_v21). For an exact historical checkout with full Git history, run this command from the project root.

```bash
git worktree add --detach ../chargecast-archive faf965d641c1683a78fa7eeb510acaf64a5c0455
```

The older V1 Poisson exports remain tracked for replay and audit. An ignore rule only affects untracked files. Review changes to these historical inputs before staging them.

## Reproducing current results

Follow the [reproduction commands](../../README.md#reproduce-v21) with a separate output directory. Keep row-level predictions, fitting logs and trial exports in `outputs/`. Publish reviewed aggregate tables and figures after verifying the run. Frozen data and manifests must remain byte-identical.

For a source-only review of the branches, fetch both remote refs and run

```bash
git diff --stat origin/main...origin/v2 -- src tests scripts app.py reproduce.py
git log --no-merges --shortstat origin/main..origin/v2 -- src tests scripts app.py reproduce.py
```

The first command compares source changes since the common ancestor. The second shows individual changes to those paths. Neither measures individual effort.
