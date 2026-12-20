import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v5_paper"))
from paper_tables5 import DAGGER, LOCKED, LOCKED_METHODS, REPORT, gain, score


def signed(value, digits=1):
    text = f"{abs(value):.{digits}f}"
    return f"$-${text}" if value < 0 else text


def span(block):
    return f"{signed(block['gain_pct'])} [{signed(block['lo_pct'])}, {signed(block['hi_pct'])}]"

OUT = HERE.parent.parent / "pgai4e_team_v4" / "generated"
LOCK_MARK = "$^{\\mathrm{L}}$"

MAIN_ROWS = (("Neither source", (("zero", "Always zero"),)),
             ("Labels, no current prices", (("last", "Last posted value"), ("noprice", "Labels only"), ("stale", "Stale prices (up to the anchor)"))),
             ("Current prices only", (("inverse", "Level inverse"), ("bounded", "Bounded least squares"))),
             ("Both", (("update", "Update (primary)"), ("raw", "Raw ($\\lambda$ kept)"), ("shiftmap", "Shift-factor inversion"), ("inverse_fair", "Level inverse, 17 candidates"),
                       ("twelve", "Twelve prices (zones and hubs)"), ("limits_neither", "No limits (matched)"), ("trees", "Extra trees"))),
             ("Not public", (("bound5", "One-run-old labels"), ("fast", "Update from a one-run-old anchor"))))

ROLE_ROWS = (("Informs", (("stale", "Stale prices"), ("twelve", "Twelve prices"), ("raw", "Raw ($\\lambda$ kept)"))),
             ("Constrains", (("limits_neither", "No limits (matched)"),)),
             ("Shapes", (("inverse_fair", "Level inverse, 17 cand."), ("shiftmap", "Shift-factor inversion"))))

LOCKED_TESTS = {"Y": {"stale", "twelve", "raw", "unbounded"}, "B": {"noprice", "inverse_fair", "shiftmap", "limits_neither", "raw"}}
FROM_LOCKED_RUN = {"stale": "update_vs_stale", "twelve": "update_vs_twelve"}


def main_table():
    lines = []
    for title, rows in MAIN_ROWS:
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for method, name in rows:
            cells = [f"\\quad {name}"]
            for p in ("Y", "B"):
                mark = DAGGER if p == "Y" and method not in LOCKED_METHODS else ""
                g = gain(p, method)
                cells += [f"{score(p, method):.1f}", "--" if g is None else span(g) + mark]
            lines.append(" & ".join(cells) + " \\\\")
    return lines


def versus(p, method):
    if method in FROM_LOCKED_RUN:
        return LOCKED[p]["pair60"]["tests"]["secondary"][FROM_LOCKED_RUN[method]]
    return REPORT[p]["secondary"][method]


def role_mark(p, method):
    if method in LOCKED_TESTS[p]:
        return LOCK_MARK
    if p == "Y" and method not in LOCKED_METHODS:
        return DAGGER
    return ""


def roles_table():
    lines = []
    for role, rows in ROLE_ROWS:
        lines.append(f"\\multicolumn{{3}}{{l}}{{\\emph{{{role}}}}} \\\\")
        for method, name in rows:
            cells = [f"\\quad {name}"] + [span(versus(p, method)) + role_mark(p, method) for p in ("Y", "B")]
            lines.append(" & ".join(cells) + " \\\\")
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in (("tab_main", main_table()), ("tab_roles", roles_table())):
        (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
        print(name, *lines, sep="\n")


if __name__ == "__main__":
    main()
