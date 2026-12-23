"""Compile the fixed-layout Markdown edition using the released CSV tables."""
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
DATA = HERE.parent / "reports/benchmark_v21/released/comparison"
SLOT = re.compile(r"\{\{(F\d+) ([\d.,:-]*)\}\}")


def results():
    """Supply the numeric columns for Tables 4, 6 and 7 from the benchmark."""
    values = {}
    with (DATA / "daily_feed/baseline/metrics.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["window"] != "90":
                continue
            key = row["model"]
            if row["period"] == "validation":
                values[key + ".validation"] = f"{float(row['rmse']):.4f}"
            elif row["period"] == "test":
                for field in ("rmse", "mae", "busy_rmse"):
                    values[key + "." + field] = f"{float(row[field]):.4f}"
                rate = float(row["busy_underprediction_rate"])
                values[key + ".under"] = f"{rate:.2%}"
                values[key + ".count"] = f"{round(rate * int(row['busy_n'])):,}"
    with (DATA / "common_sensitivity.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["window"] == "90" and row["period"] == "test":
                values[row["model"] + "." + row["run"]] = f"{float(row['rmse']):.4f}"
    return values


def typeset(text, glyphs, spacing):
    """Encode a text run using the font subset and its recorded spacing."""
    offsets = {int(pos): value for pos, value in re.findall(r"(\d+):(-?[\d.]+)", spacing)}
    tokens = []
    for pos, char in enumerate(text):
        offset = offsets.get(pos, "0")
        if char == " ":
            tokens.append(offset if float(offset) < -115 else "-250")
        else:
            if offset != "0" and float(offset) >= -115:
                tokens.append(offset)
            tokens.append("<" + glyphs[char] + ">")
    return "[" + " ".join(tokens) + "]TJ"


def main():
    markdown = (HERE / "report.md").read_text(encoding="utf-8")
    sections = re.findall(r"```text\n(.*?)\n```", markdown, flags=re.S)
    fonts = json.loads((ASSETS / "fonts.json").read_text(encoding="utf-8"))
    metrics = results()
    output = HERE / "report.pdf"
    with pymupdf.open(ASSETS / "resources.pdf") as doc, TemporaryDirectory(dir=HERE) as tmp:
        for page, section in zip(doc, sections, strict=True):
            number = page.number + 1
            layout = (ASSETS / f"page-{number:02}.layout").read_text(encoding="ascii")
            lines = section.splitlines()
            if len(lines) != len(SLOT.findall(layout)):
                raise ValueError(f"Page {number}: source and layout have different run counts")
            runs = iter(lines)

            def render(match):
                text = re.sub(r"\{([a-z_.0-9]+)\}", lambda m: metrics[m[1]], next(runs))
                return typeset(text, fonts[match[1]], match[2])

            stream = SLOT.sub(render, layout)
            doc.update_stream(page.get_contents()[0], stream.encode("ascii"))
        target = Path(tmp) / output.name
        doc.save(target, deflate=True, no_new_id=True)
        target.replace(output)
    print(f"Built {output} ({len(sections)} pages)")


if __name__ == "__main__":
    main()
