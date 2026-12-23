# ChargeCast report

[Read the PDF](report.pdf) or edit the [Overleaf source](main.tex).

## Build

Use Python 3.12 and XeLaTeX on PATH. A full TeX Live installation or MiKTeX
with the packages listed in main.tex works. From the repository root run

```sh
python report/build.py
```

The script compiles main.tex in a temporary folder, repeats XeLaTeX to resolve
references and replaces report/report.pdf after a successful build. It uses
the Python standard library. The PDF can be deleted before running the command.
For Overleaf, select XeLaTeX and set main.tex as the main document.

Use Times New Roman for the submission. The build uses the system font or
the four local files times.ttf, timesbd.ttf, timesi.ttf and timesbi.ttf beside
main.tex. The standalone font files are excluded from Git. If Times New Roman
is absent, the build uses Liberation Serif or TeX Gyre Termes. Font substitution
and TeX versions can change line breaks. Check the 16-page layout before submitting.

## Figures and results

The build uses the included PDF plots, dashboard screenshot and university logo.
It compiles the written analysis and tables in LaTeX without fitting models.
To check the released results after installing the project dependencies, run
`python -m src.models.v21.research_summary --check` at the repository root.

The optional plotting scripts from Overleaf can be run from this directory
with the project Python dependencies installed.

- `python make_eda_figures.py ..` reads the published CSV files for Figures 1 and 5.
- `python make_figures.py` draws Figures 2 and 4 from the rounded values in the script.
- Figure 3 and the dashboard screenshot are supplied as finished artwork.

These scripts overwrite their respective plots. Run the report build again after editing.
