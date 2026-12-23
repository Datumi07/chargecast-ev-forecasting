"""Compile the ChargeCast Overleaf source without touching the published input figures."""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    engine = shutil.which("xelatex")
    if not engine:
        raise SystemExit("Install XeLaTeX (TeX Live or MiKTeX) and add it to PATH.")
    output = ROOT / "report.pdf"
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        work = Path(folder)
        for name in ("main.tex", "vinuni_logo.png"):
            shutil.copyfile(ROOT / name, work / name)
        for font in ROOT.glob("times*.ttf"):
            shutil.copyfile(font, work / font.name)
        shutil.copytree(ROOT / "figures", work / "figures")
        command = [engine, "-no-shell-escape", "-halt-on-error", "-file-line-error",
                   "-interaction=nonstopmode", "main.tex"]
        for attempt in range(1, 4):
            result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(result.stdout.decode(errors="replace")[-3000:])
            log = (work / "main.log").read_text(errors="replace")
            markers = ("undefined references", "undefined citations", "Rerun to get",
                       "Please rerun", "Label(s) may have changed")
            if attempt >= 2 and not any(marker in log for marker in markers):
                break
        else:
            raise SystemExit("Unresolved references after three passes. Check main.tex.")
        for line in log.splitlines():
            if "Overfull" in line or "Missing character" in line or "Output written on" in line:
                print(line)
        (work / "main.pdf").replace(output)
    print(f"Built {output} in {attempt} passes.")


if __name__ == "__main__":
    main()
