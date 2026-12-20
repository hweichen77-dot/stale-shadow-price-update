import json
from pathlib import Path

import os

import matplotlib

os.environ["PATH"] += os.pathsep + str(Path.home() / "Library" / "TinyTeX" / "bin" / "universal-darwin")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent.parent / "v5_paper"
ROOT = HERE.parent
OUT = ROOT.parent / "pgai4e_team_v4" / "figures"
BLUE, ORANGE, VIOLET, GREEN, INK = "#2a78d6", "#eb6834", "#4a3aa7", "#2e8b57", "#0b0b0b"
NAMES = {"Y": "Year 1", "A": "Period A", "B": "Period B", "C": "Period C"}
COLORS = {"Y": BLUE, "A": VIOLET, "B": ORANGE, "C": GREEN}
MARKERS = {"Y": "o", "A": "s", "B": "D", "C": "^"}
FILES = {"Y": ("confirm", "year1", "year1"), "A": ("ext_a", "ext_a", "a"), "B": ("ext_b", "ext_b", "b"), "C": ("ext_c", "ext_c", "c")}
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}", "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "text.color": INK, "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def load():
    derived = json.loads((HERE / "derived5.json").read_text())
    return {p: {"L": json.loads((ROOT / "v4" / f"{a}_results.json").read_text()), "R": json.loads((ROOT / "v5" / f"{b}_report.json").read_text()), "D": derived[c]} for p, (a, b, c) in FILES.items()}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def timeline(ax):
    ax.set_xlim(-3, 123)
    ax.set_ylim(-1.3, 2.1)
    runs = np.arange(0, 120, 5)
    ax.scatter(runs, np.full(len(runs), 1.45), s=9, color=BLUE, zorder=3)
    ax.text(0, 1.85, "Nodal prices, seconds after each run", ha="left", va="center")
    ax.add_patch(plt.Rectangle((-1.5, 0.15), 58, 0.5, color=ORANGE, alpha=0.35, lw=0))
    ax.text(27, 0.4, "runs 12:00 to 12:55", ha="center", va="center")
    ax.annotate("", xy=(65.5, 0.4), xytext=(57, 0.4), arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8})
    ax.plot([65.5, 65.5], [0.1, 0.7], color=ORANGE, lw=1.6)
    ax.text(67, 0.4, "posted 13:05", ha="left", va="center")
    ax.plot([110, 110], [-0.1, 1.6], color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.plot([55, 55], [-0.1, 1.6], color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(108.5, -0.15, "$t$ = 13:50", ha="right", va="top")
    ax.text(53.5, -0.15, "$a(t)$ = 12:55", ha="right", va="top")
    ax.annotate("", xy=(110, 1.05), xytext=(55, 1.05), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8})
    ax.text(82.5, 1.12, r"price change $x_t$", ha="center", va="bottom")
    ax.text(82.5, 0.98, "label age 55 min", ha="center", va="top")
    ax.text(60, -0.98, r"update at $t$ $=\Pi_{[0,c_k]}\big(\theta_{a(t),k}+w_k\,\hat\Delta_{t,k}\big)$, then floor $f_k$", ha="center", va="center")
    ax.set_yticks([])
    ax.set_xticks([0, 60, 120], ["12:00", "13:00", "14:00"])
    ax.spines["left"].set_visible(False)
    ax.set_title("(a) What is public at run $t$, and the update", loc="left", fontsize=9)


def example(ax):
    d = json.loads((ROOT / "v4_paper" / "example_day.json").read_text())
    h = np.array(d["hours"])
    ax.fill_between(h, d["lo"], d["hi"], color=BLUE, alpha=0.3, linewidth=0)
    ax.step(h, d["anchor"], where="post", color=ORANGE, lw=1.2, ls=(0, (4, 1.5)), label="Last posted")
    ax.plot(h, d["estimate"], color=BLUE, lw=1.0, label="Update")
    ax.plot(h, d["truth"], color=INK, lw=0.8, label="Shadow price")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_ylim(0, None)
    ax.set_xlabel("Hour, October 30, 2024 (Central)")
    ax.set_ylabel(r"\$/MW")
    ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.5, columnspacing=0.8, borderaxespad=0.0)
    ax.set_title("(b) One day, one pair", loc="left", fontsize=9)


def figure_one():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1, 1.15]})
    timeline(a)
    example(b)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    save(fig, "fig1")


def forest(data):
    rows = (("last", "Last posted value"), ("noprice", "Labels only"), ("inverse_fair", "Level inverse, 17 cand."), ("shiftmap", "Shift-factor inversion"), ("limits_neither", "No limits (matched)"), ("raw", r"Raw ($\lambda$ kept)"))
    tested = {"Y": {"last", "raw"}, "A": set(), "B": {name for name, _ in rows}, "C": set()}
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    for i, (key, _) in enumerate(rows):
        for j, p in enumerate(FILES):
            t = data[p]["L"]["pair60"]["tests"]["primary"] if key == "last" else data[p]["R"]["secondary"][key]
            y = i + (j - 1.5) * 0.18
            filled = key in tested[p]
            ax.plot([t["lo_pct"], t["hi_pct"]], [y, y], color=COLORS[p], lw=1.1)
            ax.plot(t["gain_pct"], y, marker=MARKERS[p], ms=4.5, color=COLORS[p], mfc=COLORS[p] if filled else "white", mew=1.0, lw=0, label=NAMES[p] if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(rows)), [name for _, name in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Gain of update over each (\\%)")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.32, 1.0), handlelength=1.0, columnspacing=0.5, handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    save(fig, "fig2")


def figure_three(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1, 1.5]})
    labels = ["<20", "20-30", "30-40", "40-50", "50-60", "60-70"]
    x = np.arange(len(labels))
    for p, style in (("Y", "-"), ("B", "--")):
        bins = data[p]["D"]["age_curve"]["pair60"]["bins"]
        a.plot(x, [r["last"] for r in bins], color=ORANGE, ls=style, marker="s", ms=3.5, lw=1.2, label=f"Last posted, {NAMES[p][0].lower() + NAMES[p][1:]}")
        a.plot(x, [r["update"] for r in bins], color=BLUE, ls=style, marker="o", ms=3.5, lw=1.2, label=f"Update, {NAMES[p][0].lower() + NAMES[p][1:]}")
    a.set_xticks(x, labels)
    a.set_ylim(0, 135)
    a.set_xlabel("Age of newest posted label (min)")
    a.set_ylabel(r"Mean interval score (\$/MW)")
    a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.8, columnspacing=0.8, borderaxespad=0.2)
    position, ticks, names = 0, [], []
    for p in FILES:
        monthly = data[p]["L"]["pair60"]["tests"]["descriptive"]["monthly"]
        for month, value in monthly.items():
            b.bar(position, value, width=0.75, color=COLORS[p], label=NAMES[p] if month == next(iter(monthly)) else None)
            if month[5:] in ("01", "07"):
                ticks.append(position)
                names.append(("Jan " if month[5:] == "01" else "Jul ") + month[2:4])
            position += 1
        if p != "C":
            b.axvline(position - 0.5, color=INK, lw=0.5, ls=(0, (2, 2)))
    b.set_xticks(ticks, names)
    b.set_xlim(-0.7, position - 0.3)
    b.set_ylabel("Gain over last posted (\\%)")
    b.set_xlabel("Month, September 2024 to October 2026")
    b.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1.0, columnspacing=0.8, borderaxespad=0.0)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    save(fig, "fig3")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    figure_one()
    forest(data)
    figure_three(data)
    print("ok")
