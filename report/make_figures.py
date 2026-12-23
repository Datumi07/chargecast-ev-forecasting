"""Dot plots for Figures 2 and 4 (values from the V2.1 released CSVs)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path

for f in ("times.ttf", "timesbd.ttf"):
    if Path(f).is_file():
        fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Times New Roman" if any(f.name == "Times New Roman" for f in fm.fontManager.ttflist) else "serif", "font.size": 10, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, TEAL, RED, GOLD = "#1B365D", "#0F6B62", "#A93226", "#C07A1E"


def finish(fig, ax, name):
    for a in ax:
        a.grid(axis="x", alpha=.3)
        a.legend(frameon=False, fontsize=9, loc="upper center",
                 bbox_to_anchor=(.5, -.24), ncol=3, handletextpad=.2, columnspacing=.8)
    fig.tight_layout(w_pad=2)
    fig.savefig("figures/" + name, bbox_inches="tight")
    plt.close(fig)


# Figure 2
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0))
names = ["LightGBM", "Cat. Ridge", "Shared Poisson", "Mean-7", "Lag-7"]
val = [1.1462, 1.1639, 1.1659, 1.2297, 1.5527]
test = [1.1421, 1.1634, 1.1640, 1.2432, 1.5626]
y = range(len(names))
a.scatter(val, y, s=55, facecolors="none", edgecolors=NAVY, label="July validation")
a.scatter(test, y, s=18, color=NAVY, label="Sep test")
for i, v in enumerate(test):
    a.text(v + .022, i, f"{v:.4f}", va="center", fontsize=9)
a.set_yticks(list(y), names); a.invert_yaxis(); a.set_xlim(1.1, 1.66)
a.set_xlabel("RMSE (lower is better)"); a.set_title("(a) Validation vs. test (90-day)")
m = names[:3]
for vals, off, col, mk, lab in (([1.1455, 1.1664, 1.1702], -.15, GOLD, "s", "30d features"),
                                ([1.1421, 1.1634, 1.1640], .15, NAVY, "o", "90d features")):
    pos = [i + off for i in range(3)]
    b.scatter(vals, pos, color=col, marker=mk, s=30, label=lab)
    for v, p in zip(vals, pos):
        b.text(v + .0013, p, f"{v:.4f}", va="center", fontsize=9)
b.set_yticks(range(3), m); b.set_ylim(2.5, -.5); b.set_xlim(1.14, 1.177)
b.set_xlabel("Sep test RMSE"); b.set_title("(b) Lookback: 30d vs. 90d")
finish(fig, (a, b), "fig2_rq1_model_comparison.pdf")

# Figure 4
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.2))
pts = [("LightGBM 90d", 83.43, 2.5900, "o", NAVY), ("Cat. Ridge", 84.88, 2.6284, "s", "#2E86C1"),
       ("Poisson", 83.46, 2.6365, "^", TEAL), ("Mean-7", 80.39, 2.6412, "D", GOLD),
       ("Lag-7", 68.93, 3.1396, "v", RED)]
for n, x, yv, mk, c in pts:
    a.scatter(x, yv, marker=mk, color=c, s=34, label=n)
a.scatter(82.76, 2.5740, s=55, facecolors="none", edgecolors=NAVY, label="LightGBM 30d")
a.set_xlim(66, 88); a.set_ylim(2.45, 3.22)
a.set_xlabel("Busy days underpredicted (%)"); a.set_ylabel("Busy-day RMSE")
a.set_title("(a) Busy-day trade-off")
for vals, off, col, mk, lab in (([1.1525, 1.1687, 1.1714], -.2, NAVY, "o", "Daily"),
                                ([1.1522, 1.1669, 1.1733], 0, TEAL, "^", "Conservative"),
                                ([1.2769, 1.2452, 1.2545], .2, RED, "s", "Monthly")):
    pos = [i + off for i in range(3)]
    b.scatter(vals, pos, color=col, marker=mk, s=30, label=lab)
    for v, p in zip(vals, pos):
        if off:
            b.text(v + .005, p, f"{v:.4f}", va="center", fontsize=8.5)
b.set_yticks(range(3), ["LightGBM", "Cat. Ridge", "Poisson"]); b.set_ylim(2.5, -.5)
b.set_xlim(1.135, 1.315); b.set_xlabel("Sep RMSE (common keys)")
b.set_title("(b) Delivery sensitivity")
finish(fig, (a, b), "fig4_rq3_busy_and_delay.pdf")
