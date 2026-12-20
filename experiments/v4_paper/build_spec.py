import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
C, D, L, P, T, X, S, K, R = "v4/confirm_results.json", "v4_paper/derived.json", "v4_paper/limits_split.json", "v4_paper/posting.json", "v4_paper/timing.json", "v4_paper/example_day.json", "v4_paper/limits_steps.json", "v4_paper/directions.json", "v4_paper/cleanroom_summary.json"
LETTER = {"pair60": "PairsSixty", "pair20": "PairsTwenty", "element60": "ElementsSixty", "element20": "ElementsTwenty"}
MONTHS = {"2024-09": "Sep", "2024-10": "Oct", "2024-11": "Nov", "2024-12": "Dec", "2025-01": "Jan", "2025-02": "Feb", "2025-03": "Mar", "2025-04": "Apr", "2025-05": "May", "2025-06": "Jun", "2025-07": "Jul", "2025-08": "Aug"}


def entry(name, file, key, fmt="{:.1f}", claim="", **extra):
    return {"name": name, "file": file, "key": [str(k) for k in key], "fmt": fmt, "claim": claim, **extra}


def build():
    out = []
    for part, suffix in (("gain_pct", ""), ("lo_pct", "Lo"), ("hi_pct", "Hi")):
        for s, word in LETTER.items():
            out.append(entry(f"gain{word}{suffix}", C, [s, "tests", "primary", part], claim="C1" if s == "pair60" else "C6"))
        out.append(entry(f"maeGain{suffix}", C, ["pair60", "tests", "descriptive", "primary_mae", part], claim="C1"))
        out.append(entry(f"bindingGain{suffix}", C, ["pair60", "tests", "descriptive", "primary_binding", part], claim="C1"))
        out.append(entry(f"boundFive{suffix}", C, ["pair60", "tests", "descriptive", "bound5", part], claim="C4"))
        for test, word in (("update_vs_unbounded", "vsFree"), ("update_vs_twelve", "vsTwelve"), ("update_vs_stale", "vsStale"), ("update_vs_raw", "vsRaw")):
            out.append(entry(f"{word}{suffix}", C, ["pair60", "tests", "secondary", test, part], claim="C2"))
            for s in ("pair20", "element60", "element20"):
                out.append(entry(f"{word}{LETTER[s]}{suffix}", C, [s, "tests", "secondary", test, part], claim="C6"))
    for s in LETTER:
        out.append(entry(f"rawHolm{LETTER[s]}", C, [s, "tests", "secondary", "update_vs_raw", "p_holm"], "{:.2f}", "C2"))
    for m, word in MONTHS.items():
        out.append(entry(f"month{word}", C, ["pair60", "tests", "descriptive", "monthly", m], claim="C1"))
        out.append(entry(f"monthFive{word}", C, ["pair60", "tests", "descriptive", "monthly_bound5", m], claim="C4"))
    for method in ("last", "update", "bound5", "zero", "unbounded", "raw", "twelve", "stale", "inverse", "bounded", "trees"):
        word = method.replace("5", "Five").capitalize()
        base = ["means", "pair60", "methods", method]
        out += [entry(f"score{word}", D, base + ["score"], claim="C1"), entry(f"mae{word}", D, base + ["mae"], "{:.2f}", "C1"), entry(f"width{word}", D, base + ["width"], claim="C5"),
                entry(f"cover{word}", D, base + ["cover"], "{:.3f}", "C5"), entry(f"coverPos{word}", D, base + ["cover_positive"], "{:.3f}", "C5"), entry(f"coverAct{word}", D, base + ["cover_active"], "{:.3f}", "C5")]
        if method not in ("last", "update"):
            out.append(entry(f"rel{word}", D, base + ["gain_pct"], claim="C3"))
    m = ["means", "pair60"]
    out += [entry("runsKnown", D, m + ["runs_known"], "{:.0f}", "S", thousands=True), entry("runsAll", D, m + ["runs_all"], "{:.0f}", "S", thousands=True), entry("pairRuns", D, m + ["pair_runs"], "{:.2f}", "S", scale=1e-6),
            entry("meanSet", D, m + ["mean_set"], "{:.1f}", "S"), entry("minSet", D, m + ["min_set"], "{:.0f}", "S"), entry("daysFullSet", D, m + ["days_at_full_set"], "{:.0f}", "S"),
            entry("nodesMean", D, m + ["nodes_mean"], "{:.0f}", "S"), entry("nodesMin", D, m + ["nodes_min"], "{:.0f}", "S"), entry("nodesMax", D, m + ["nodes_max"], "{:.0f}", "S"),
            entry("positiveShare", D, m + ["share_positive_labels"], "{:.1f}", "C5", scale=100), entry("massShare", D, m + ["mass_share"], "{:.0f}", "C5", scale=100), entry("bindingShare", D, m + ["binding_share"], "{:.1f}", "S", scale=100),
            entry("activeShare", D, m + ["methods", "update", "share_active"], "{:.1f}", "C5", scale=100)]
    for s in ("pair20", "element60", "element20"):
        out.append(entry(f"massShare{LETTER[s]}", D, ["means", s, "mass_share"], "{:.0f}", "C6", scale=100))
        out.append(entry(f"boundFive{LETTER[s]}", C, [s, "tests", "descriptive", "bound5", "gain_pct"], claim="C4"))
        out.append(entry(f"inverse{LETTER[s]}", C, [s, "tests", "descriptive", "others", "inverse", "gain_pct"], claim="C3"))
    r = ["robustness", "pair60"]
    for block, word in (("block1", "One"), ("block14", "Fourteen"), ("block30", "Thirty")):
        out += [entry(f"block{word}Lo", D, r + [block, "lo_pct"], claim="A4"), entry(f"block{word}Hi", D, r + [block, "hi_pct"], claim="A4")]
    out += [entry("noBestDays", D, r + ["without_10_best_days", "gain_pct"], claim="A4"), entry("noAugust", D, r + ["without_august", "gain_pct"], claim="A4"),
            entry("daysBetter", D, r + ["days_better"], "{:.0f}", "A4"), entry("daysBetterShare", D, r + ["share_days_better"], "{:.0f}", "A4", scale=100), entry("medianDay", D, r + ["median_day_gain_pct"], claim="A4"),
            entry("vsInverse", D, r + ["update_vs_inverse_pct"], claim="A7"), entry("shareOfFive", D, r + ["share_of_bound5_gain"], "{:.0f}", "C4", scale=100), entry("daysBeatsFive", D, r + ["days_update_beats_bound5"], "{:.0f}", "A7"),
            entry("worstDayLast", D, r + ["worst_day_absolute", "last"], claim="A4"), entry("worstDayUpdate", D, r + ["worst_day_absolute", "update"], claim="A4")]
    a = ["ages"]
    out += [entry("ageMedian", D, a + ["age_median"], "{:.0f}", "F"), entry("ageShare", D, a + ["share_age_9p5_to_65p5"], "{:.1f}", "F", scale=100), entry("ageMax", D, a + ["age_max"], "{:.0f}", "F"), entry("unknownRuns", D, a + ["unknown_runs_test"], "{:.0f}", "F")]
    e = ["equal_price"]
    out += [entry("flatRuns", D, e + ["flat_runs"], "{:.0f}", "C7", thousands=True), entry("flatWithRows", D, e + ["flat_with_rows"], "{:.0f}", "C7", thousands=True), entry("flatNoRows", D, e + ["flat_without_rows"], "{:.0f}", "C7", thousands=True),
            entry("flatPositive", D, e + ["flat_with_positive"], "{:.0f}", "C7"), entry("spreadRuns", D, e + ["spread_runs_known"], "{:.0f}", "C7", thousands=True), entry("flatMedianTotal", D, e + ["flat_positive_median_total"], "{:.3f}", "C7"),
            entry("flatMaxTotal", D, e + ["flat_positive_max_total"], "{:.0f}", "C7")]
    b = ["labels"]
    out += [entry("pairsPositive", D, b + ["pairs_positive"], "{:.0f}", "F", thousands=True), entry("elementsPositive", D, b + ["elements_positive"], "{:.0f}", "F"), entry("multiShare", D, b + ["elements_multi_contingency_share"], "{:.0f}", "F", scale=100),
            entry("bindingMean", D, b + ["binding_pairs_per_binding_run_mean"], "{:.1f}", "F"), entry("priceMedian", D, b + ["price_median"], "{:.0f}", "F"), entry("priceMax", D, b + ["price_max"], "{:.0f}", "F", thousands=True),
            entry("atCapShare", D, b + ["share_at_cap"], "{:.1f}", "F", scale=100), entry("topTenMass", D, b + ["top10_pair_mass_share"], "{:.0f}", "F", scale=100), entry("settlementPoints", D, b + ["settlement_points"], "{:.0f}", "F", thousands=True)]
    for i, (lo, hi) in enumerate(((10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70))):
        word = ("TenTwenty", "TwentyThirty", "ThirtyForty", "FortyFifty", "FiftySixty", "SixtySeventy")[i]
        for k in ("last", "update", "gain_pct"):
            out.append(entry(f"age{k.replace('_pct', '').capitalize()}{word}", D, ["age_curve", "pair60", "bins", i, k], claim="A1"))
    for v, word in (("update", "Full"), ("estimate_only", "EstimateOnly"), ("interval_only", "IntervalOnly"), ("neither", "Neither"), ("no_floor", "NoFloor"), ("w1_no_floor", "NoBlend")):
        out += [entry(f"split{word}", L, ["variants", v, "gain_vs_last_pct"], claim="A2"), entry(f"splitMae{word}", L, ["variants", v, "mae_gain_vs_last_pct"], claim="A2")]
    for step, word in (("unbounded", "Locked"), ("groups", "Groups"), ("groups_floor", "Floor"), ("groups_floor_cut", "Estimate"), ("cut", "Cut")):
        for part, suffix in (("gain_pct", ""), ("lo_pct", "Lo"), ("hi_pct", "Hi")):
            out.append(entry(f"step{word}{suffix}", S, ["steps", step, "score_gain", part], claim="A2b"))
            out.append(entry(f"stepMae{word}{suffix}", S, ["steps", step, "mae_gain", part], claim="A2b"))
    out += [entry("edgeShare", S, ["edge_share"], "{:.0f}", "A2b", scale=100), entry("keptShare", S, ["kept_share"], "{:.0f}", "A2b", scale=100), entry("pairDays", S, ["pair_days"], "{:.0f}", "A2b", thousands=True)]
    out += [entry("noFlagged", D, ["robustness", "pair60", "without_flagged_days", "gain_pct"], claim="A10"), entry("flaggedDays", D, ["robustness", "pair60", "flagged_days"], "{:.0f}", "A10")]
    out += [entry("textOnly", R, ["gain_text_only"], claim="R"), entry("lockedSameDays", R, ["gain_locked_same_days"], claim="R"), entry("sampleDays", R, ["days_text_only"], "{:.0f}", "R"), entry("noClip", R, ["no_clip_gain"], claim="R"),
            entry("rawFoldFlip", R, ["raw_without_fold_standardizing"], claim="R"), entry("unwritten", R, ["choices"], "{:.0f}", "R")]
    out += [entry("zeroShare", D, m + ["share_zero_labels"], "{:.1f}", "C5", scale=100), entry("unmonitored", D, m + ["unmonitored_mass_share"], "{:.0f}", "C5", scale=100), entry("lateFiles", P, ["lmp_later_than_60s"], "{:.0f}", "F"),
            entry("bothDirections", K, ["pairs_both_directions"], "{:.0f}", "F")]
    out += [entry("devMin", D, ["development", "min"], "{:.0f}", "A10"), entry("devMax", D, ["development", "max"], "{:.0f}", "A10")]
    out += [entry("lmpSeconds", P, ["lmp_seconds_median"], "{:.0f}", "F"), entry("lmpWithinMinute", P, ["lmp_share_within_60s"], "{:.2f}", "F", scale=100), entry("shadowFiles", P, ["shadow_files"], "{:.0f}", "F", thousands=True), entry("shadowOutside", P, ["shadow_outside"], "{:.0f}", "F")]
    out += [entry("fitSeconds", T, ["fit_seconds_mean"], "{:.1f}", "A9"), entry("runMicros", T, ["run_ms_mean"], "{:.0f}", "A9", scale=1000), entry("fitSecondsMax", T, ["fit_seconds_max"], "{:.1f}", "A9")]
    out += [entry("exampleGain", X, ["gain_pct"], claim="A8"), entry("exampleMaeLast", X, ["mae_last"], "{:.0f}", "A8"), entry("exampleMaeUpdate", X, ["mae_update"], "{:.0f}", "A8"), entry("exampleCover", X, ["coverage"], "{:.2f}", "A8")]
    return out


if __name__ == "__main__":
    spec = {"base": str(HERE.parent), "output": "numbers.tex", "code_dirs": ["v4", "v4_paper"], "numbers": build()}
    names = [n["name"] for n in spec["numbers"]]
    assert len(names) == len(set(names)) and all(n.isalpha() for n in names)
    target = HERE.parent.parent / "pgai4e_v4" / "spec.json"
    target.write_text(json.dumps(spec, indent=1))
    print(len(names), "numbers in spec")
