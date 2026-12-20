import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "pgai4e_v4" / "figures"
BLUE, ORANGE, VIOLET, INK = "#2a78d6", "#eb6834", "#4a3aa7", "#0b0b0b"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def example():
    d = json.loads((HERE / "example_day.json").read_text())
    h = np.array(d["hours"])
    fig, ax = plt.subplots(figsize=(3.3, 2.15))
    ax.fill_between(h, d["lo"], d["hi"], color=BLUE, alpha=0.22, linewidth=0, label="Update, 90% interval")
    ax.plot(h, d["truth"], color=INK, lw=2.4, label="Shadow price")
    ax.step(h, d["anchor"], where="post", color=ORANGE, lw=1.1, ls=(0, (4, 1.5)), label="Last posted value")
    ax.plot(h, d["estimate"], color=BLUE, lw=0.9, label="Update")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_ylim(0, None)
    ax.set_xlabel("Hour of October 30, 2024 (Central)")
    ax.set_ylabel("\\$/MW".replace("\\$", r"\$"))
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "example.pdf")
    fig.savefig(OUT / "example.png", dpi=220)


def ages_months():
    d = json.loads((HERE / "derived.json").read_text())
    c = json.loads((HERE.parent / "v4/confirm_results.json").read_text())["pair60"]["tests"]["descriptive"]
    bins = d["age_curve"]["pair60"]["bins"]
    labels = ["under 20", "20-30", "30-40", "40-50", "50-60", "60-70"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(bins))
    for key, color, marker, name in (("inverse", VIOLET, "^", "Level inverse"), ("last", ORANGE, "s", "Last posted value"), ("update", BLUE, "o", "Update"), ("bound5", INK, "D", "Previous-run labels")):
        a.plot(x, [r[key] for r in bins], color=color, marker=marker, ms=4, lw=1.4, label=name)
    a.set_xticks(x, labels, fontsize=7)
    a.set_ylim(0, 150)
    a.set_xlabel("Age of newest posted label (minutes)")
    a.set_ylabel("Mean interval score (\\$/MW)".replace("\\$", r"\$"))
    a.legend(frameon=False, fontsize=6.6, ncol=2, loc="lower left", handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)
    months = list(c["monthly"])
    names = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    x = np.arange(len(months))
    b.bar(x, [c["monthly"][m] for m in months], width=0.62, color=BLUE, label="Update")
    b.plot(x, [c["monthly_bound5"][m] for m in months], color=INK, marker="D", ms=4, lw=0, label="Previous-run labels")
    b.set_xticks(x, names, fontsize=7)
    b.set_ylim(0, 85)
    b.set_xlabel("Month, September 2024 to August 2025")
    b.set_ylabel("Gain over last posted value (%)")
    b.legend(frameon=False, fontsize=7, ncol=2, loc="upper left", borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "ages_months.pdf")
    fig.savefig(OUT / "ages_months.png", dpi=220)


if __name__ == "__main__":
    example()
    ages_months()
