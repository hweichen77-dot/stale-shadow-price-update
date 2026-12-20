import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parent / "pgai4e_v4" / "generated"
C = json.loads((ROOT / "v4/confirm_results.json").read_text())
D = json.loads((HERE / "derived.json").read_text())
S = json.loads((HERE / "limits_steps.json").read_text())


def signed(value, digits=1):
    text = f"{abs(value):.{digits}f}"
    return f"$-${text}" if round(value, digits) < 0 else text


def span(block):
    return f"[{signed(block['lo_pct'])}, {signed(block['hi_pct'])}]"


def main_table():
    rows = (("last", "Last posted value"), ("update", "Update (ours)"), None, ("raw", "\\quad raw price changes"), ("unbounded", "\\quad no sign or cap limits"), ("twelve", "\\quad 12 zone and hub prices"),
            ("stale", "\\quad prices up to last posting"), None, ("trees", "Extra trees, same features"), ("inverse", "Level inverse (ridge)"), ("bounded", "Bounded least squares"), ("zero", "Always zero"), None, ("bound5", "Labels from previous run (oracle)"))
    lines = []
    for row in rows:
        if row is None:
            lines.append("\\midrule")
            continue
        key, name = row
        m = D["means"]["pair60"]["methods"][key]
        gain = "--" if key == "last" else signed(m["gain_pct"])
        bold = (lambda x: f"\\textbf{{{x}}}") if key == "update" else (lambda x: x)
        active = "--" if key == "zero" else f"{m['cover_active']:.3f}"
        lines.append(" & ".join([bold(name), bold(f"{m['score']:.1f}"), bold(gain), f"{m['mae']:.2f}", f"{m['width']:.1f}", f"{m['cover_positive']:.3f}", active]) + " \\\\")
    return lines


def tests_table():
    t = C["pair60"]["tests"]
    lines = ["\\multicolumn{3}{l}{\\emph{Locked before the run}} \\\\", f"Last posted value (primary) & {signed(t['primary']['gain_pct'])} {span(t['primary'])} & $<$0.001 \\\\"]
    names = {"update_vs_stale": "Prices up to last posting", "update_vs_twelve": "12 zone and hub prices", "update_vs_unbounded": "No sign or cap limits", "update_vs_raw": "Raw price changes"}
    for key, name in names.items():
        v = t["secondary"][key]
        p = "$<$0.001" if v["p_holm"] < 0.001 else f"{v['p_holm']:.2f}"
        lines.append(f"{name} & {signed(v['gain_pct'])} {span(v)} & {p} \\\\")
    lines += ["\\midrule", "\\multicolumn{3}{l}{\\emph{Added later, no limits control made closer to update}} \\\\"]
    steps = (("groups", "+ group by absolute estimate"), ("groups_floor", "+ floor grid"), ("groups_floor_cut", "+ interval cut to $[0,c_k]$"), ("cut", "Locked control, only interval cut"))
    for key, name in steps:
        v = S["steps"][key]["score_gain"]
        lines.append(f"{name} & {signed(v['gain_pct'])} {span(v)} & -- \\\\")
    return lines


def sets_table():
    names = {"pair60": "60 pairs (main)", "pair20": "20 pairs", "element60": "60 elements", "element20": "20 elements"}
    lines = []
    for key, name in names.items():
        t = C[key]["tests"]
        five = t["descriptive"]["bound5"]["gain_pct"]
        inverse = t["descriptive"]["others"]["inverse"]["gain_pct"]
        lines.append(f"{name} & {100 * D['means'][key]['mass_share']:.0f} & {signed(t['primary']['gain_pct'])} {span(t['primary'])} & {signed(inverse)} & {signed(five)} \\\\")
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in (("tab_main", main_table()), ("tab_tests", tests_table()), ("tab_sets", sets_table())):
        (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
        print(name, *lines, sep="\n")


if __name__ == "__main__":
    main()
