import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parent / "pgai4e_v5" / "generated"
D = json.loads((HERE / "derived5.json").read_text())
LOCKED = {p: json.loads((ROOT / "v4" / f"{n}_results.json").read_text()) for p, n in (("Y", "confirm"), ("B", "ext_b"))}
REPORT = {p: json.loads((ROOT / "v5" / f"{n}_report.json").read_text()) for p, n in (("Y", "year1"), ("B", "ext_b"))}
KEY = {"Y": "year1", "B": "b"}
LOCKED_METHODS = {"zero", "last", "update", "raw", "unbounded", "twelve", "stale", "inverse", "bounded", "trees", "bound5"}
DAGGER = "$^\\dagger$"


def signed(value, digits=1):
    text = f"{abs(value):.{digits}f}"
    return f"$-${text}" if round(value, digits) < 0 else text


def span(block):
    return f"{signed(block['gain_pct'])} [{signed(block['lo_pct'])}, {signed(block['hi_pct'])}]"


def score(p, method):
    if method in LOCKED_METHODS:
        return D[KEY[p]]["means"]["pair60"]["methods"][method]["score"]
    return REPORT[p]["methods"][method]["score"]


def gain(p, method):
    if method == "last":
        return None
    if method == "update":
        return LOCKED[p]["pair60"]["tests"]["primary"]
    if method == "bound5":
        return LOCKED[p]["pair60"]["tests"]["descriptive"]["bound5"]
    if method in LOCKED_METHODS:
        return LOCKED[p]["pair60"]["tests"]["descriptive"]["others"][method]
    return REPORT[p]["gain_vs_last"][method]


def main_table():
    groups = (("Neither source", (("zero", "Always zero"),)),
              ("Labels, no current prices", (("last", "Last posted value"), ("noprice", "Ridge on labels, no prices"), ("stale", "Update, prices up to the anchor"))),
              ("Current prices only", (("inverse", "Level inverse"), ("bounded", "Bounded least squares"))),
              ("Both", (("update", "Update (primary)"), ("raw", "Update, $\\lambda$ kept (raw)"), ("shiftmap", "Shift-factor inversion"), ("inverse_fair", "Level inverse, 17 candidates"),
                        ("twelve", "Update, 12 zone and hub prices"), ("limits_neither", "Update, no limits (matched)"), ("trees", "Extra trees, same features"))),
              ("Not public", (("bound5", "Labels one run old"), ("fast", "Update from one-run-old anchor"))))
    lines = []
    for title, rows in groups:
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for method, name in rows:
            cells = [f"\\quad {name}"]
            for p in ("Y", "B"):
                mark = DAGGER if p == "Y" and method not in LOCKED_METHODS else ""
                g = gain(p, method)
                cells += [f"{score(p, method):.1f}", "--" if g is None else span(g) + mark]
            lines.append(" & ".join(cells) + " \\\\")
    return lines


def limits_table():
    lines = []
    for method, name in (("limits_neither", "Neither"), ("limits_cut", "Interval cut only"), ("limits_project", "Projection only"), ("update", "Both (update)")):
        cells = [name]
        for p in ("Y", "B"):
            g = gain(p, method)
            cells.append(span(g) + (DAGGER if p == "Y" and method != "update" else ""))
        lines.append(" & ".join(cells) + " & & \\\\")
    lines.append("\\midrule")
    names = {"pair60": "60 pairs (main)", "pair20": "20 pairs", "element60": "60 elements", "element20": "20 elements"}
    for key, name in names.items():
        cells = [name]
        for p in ("Y", "B"):
            t = LOCKED[p][key]["tests"]
            cells.append(f"{span(t['primary'])}")
        raw = LOCKED["B"][key]["tests"]["secondary"]["update_vs_raw"]
        mass = 100 * D["b"]["means"][key]["mass_share"]
        lines.append(" & ".join(cells) + f" & {signed(raw['gain_pct'])} & {mass:.0f} \\\\")
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in (("tab_main", main_table()), ("tab_limits", limits_table())):
        (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
        print(name, *lines, sep="\n")


if __name__ == "__main__":
    main()
