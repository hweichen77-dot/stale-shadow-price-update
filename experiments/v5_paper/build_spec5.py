import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERIODS = {"Y": ("confirm", "year1", "year1"), "A": ("ext_a", "ext_a", "a"), "B": ("ext_b", "ext_b", "b"), "C": ("ext_c", "ext_c", "c")}
D, F = "v5_paper/derived5.json", "v5_paper/claims5.json"
OLD = {"P": "v4_paper/posting.json", "T": "v4_paper/timing.json", "X": "v4_paper/example_day.json", "R": "v4_paper/cleanroom_summary.json", "K": "v4_paper/directions.json"}
SETS = {"pair20": "PairsTwenty", "element60": "ElementsSixty", "element20": "ElementsTwenty"}
PARTS = (("gain_pct", ""), ("lo_pct", "Lo"), ("hi_pct", "Hi"))
VALUE = (("value", ""), ("lo", "Lo"), ("hi", "Hi"))


def entry(name, file, key, fmt="{:.1f}", claim="", **extra):
    return {"name": name, "file": file, "key": [str(k) for k in key], "fmt": fmt, "claim": claim, **extra}


def period(p, locked, report, key):
    L, R = f"v4/{locked}_results.json", f"v5/{report}_report.json"
    out = []
    for part, s in PARTS:
        out.append(entry(f"gainUpdate{p}{s}", L, ["pair60", "tests", "primary", part], claim="C1"))
        out.append(entry(f"maeGain{p}{s}", L, ["pair60", "tests", "descriptive", "primary_mae", part], claim="C1"))
        out.append(entry(f"bindingGain{p}{s}", L, ["pair60", "tests", "descriptive", "primary_binding", part], claim="C1"))
        for m, word in (("zero", "Zero"), ("unbounded", "Free"), ("twelve", "Twelve"), ("stale", "Stale"), ("inverse", "Inverse"), ("bounded", "Bounded"), ("trees", "Trees")):
            out.append(entry(f"rel{word}{p}{s}", L, ["pair60", "tests", "descriptive", "others", m, part], claim="C3"))
        for m, word in (("raw", "Raw"), ("limits_neither", "Neither"), ("limits_cut", "Cut"), ("limits_project", "Project"), ("crossfit", "Cross"), ("inverse_fair", "Fair"), ("shiftmap", "Map"), ("noprice", "NoPrice"), ("prevrun", "Prev"), ("fast", "Fast")):
            out.append(entry(f"rel{word}{p}{s}", R, ["gain_vs_last", m, part], claim="C3"))
        for m, word in (("noprice", "NoPrice"), ("inverse_fair", "Fair"), ("shiftmap", "Map"), ("limits_neither", "Neither"), ("raw", "Raw")):
            out.append(entry(f"vs{word}{p}{s}", R, ["secondary", m, part], claim="C2"))
        for m, word in (("update_vs_limits_cut", "UpdateCut"), ("update_vs_limits_project", "UpdateProject"), ("cut_vs_neither", "CutNeither"), ("project_vs_neither", "ProjectNeither"), ("fast_vs_prevrun", "FastPrev"), ("crossfit_vs_update", "CrossUpdate"), ("update_vs_inverse", "UpdateInverse"), ("update_vs_unbounded", "UpdateFree")):
            out.append(entry(f"con{word}{p}{s}", R, ["contrasts", m, "score", part], claim="C5"))
        out.append(entry(f"neitherMae{p}{s}", R, ["neither_mae", part], claim="C5"))
        out.append(entry(f"market{p}{s}", R, ["market", "update_gain_pct" if part == "gain_pct" else part], claim="C11"))
        for m, word in (("update_vs_twelve", "Twelve"), ("update_vs_stale", "Stale"), ("update_vs_unbounded", "Free")):
            out.append(entry(f"vs{word}{p}{s}", L, ["pair60", "tests", "secondary", m, part], claim="C4"))
        for st, word in SETS.items():
            out.append(entry(f"gain{word}{p}{s}", L, [st, "tests", "primary", part], claim="C6"))
    for m, word in (("noprice", "NoPrice"), ("inverse_fair", "Fair"), ("shiftmap", "Map"), ("limits_neither", "Neither"), ("raw", "Raw")):
        out.append(entry(f"holm{word}{p}", R, ["secondary", m, "p_holm"], "{:.3f}", "C2"))
    out.append(entry(f"holmRawLocked{p}", L, ["pair60", "tests", "secondary", "update_vs_raw", "p_holm"], "{:.2f}", "C7"))
    out.append(entry(f"pPrimary{p}", L, ["pair60", "tests", "primary", "p"], "{:.4f}", "C1"))
    for v, s in VALUE:
        for who, word in (("update", "Update"), ("last", "Last")):
            out.append(entry(f"coverAct{word}{p}{s}", R, ["methods", who, "active", "cover", v], "{:.3f}", "C8"))
            out.append(entry(f"coverPos{word}{p}{s}", R, ["methods", who, "positive", "cover", v], "{:.3f}", "C8"))
            out.append(entry(f"coverCommon{word}{p}{s}", R, ["methods", who, "common", "cover", v], "{:.3f}", "C8"))
            for metric, mword in (("precision", "Precision"), ("recall", "Recall"), ("f1", "Fone"), ("top1", "TopOne"), ("starts_found", "Starts"), ("start_calls_true", "StartCalls"), ("releases_found", "Releases")):
                out.append(entry(f"{mword.lower()}{word}{p}{s}", R, ["methods", who, metric, v], "{:.2f}" if metric in ("precision", "recall", "f1") else "{:.0f}", "C9", **({} if metric in ("precision", "recall", "f1") else {"scale": 100})))
        out.append(entry(f"shareOfPrev{p}{s}", R, ["share_of_prevrun", v], "{:.0f}", "C10", scale=100))
        out.append(entry(f"shareOfFast{p}{s}", R, ["share_of_fast", v], "{:.0f}", "C10", scale=100))
    for i, word in ((0, "Low"), (1, "Mid"), (2, "High")):
        out.append(entry(f"coverGroup{word}{p}", R, ["methods", "update", "groups", i, "cover", "value"], "{:.3f}", "C8"))
    out += [entry(f"foneDiff{p}Lo", R, ["f1_update_minus_last", "lo"], "{:.3f}", "C9"), entry(f"foneDiff{p}Hi", R, ["f1_update_minus_last", "hi"], "{:.3f}", "C9")]
    out += [entry(f"massShare{p}", R, ["market", "mass_share"], "{:.0f}", "C11", scale=100), entry(f"outsidePosted{p}", R, ["market", "outside_posted_share"], "{:.0f}", "C11", scale=100), entry(f"marketMap{p}", R, ["market", "shiftmap_gain_pct"], claim="C11")]
    out += [entry(f"pairsAll{p}", R, ["by_pair", "pairs"], "{:.0f}", "C13"), entry(f"pairsUsed{p}", R, ["by_pair", "pairs_used"], "{:.0f}", "C13"), entry(f"pairMedian{p}", R, ["by_pair", "median_gain_pct"], claim="C13"),
            entry(f"pairImproved{p}", R, ["by_pair", "share_improved"], "{:.0f}", "C13", scale=100), entry(f"withoutTen{p}", R, ["by_pair", "without_ten_pct"], claim="C13")]
    ph = ["physics"]
    out += [entry(f"seenShare{p}", R, ph + ["seen_share"], "{:.0f}", "C12", scale=100), entry(f"crowdedShare{p}", R, ph + ["crowded_share"], "{:.1f}", "C12", scale=100),
            entry(f"rankNodes{p}", R, ph + ["rank_nodes"], "{:.0f}", "C12"), entry(f"rankTwelve{p}", R, ph + ["rank_twelve"], "{:.0f}", "C12"),
            entry(f"contrastNodes{p}", R, ph + ["contrast_nodes"], "{:.2f}", "C12"), entry(f"contrastTwelve{p}", R, ph + ["contrast_twelve"], "{:.3f}", "C12")]
    for fit, word in (("level_all", "LevelAll"), ("level_seen", "LevelSeen"), ("change_all", "ChangeAll"), ("change_seen", "ChangeSeen")):
        out += [entry(f"fit{word}{p}", R, ph + [fit, "median_day"], "{:.3f}", "C12"), entry(f"fitPooled{word}{p}", R, ph + [fit, "pooled"], "{:.2f}", "C12")]
    out += [entry(f"days{p}", R, ["days"], "{:.0f}", "S"), entry(f"daysBetter{p}", R, ["days_better"], "{:.0f}", "C1"), entry(f"runsKnown{p}", R, ["runs_known"], "{:.0f}", "S", thousands=True), entry(f"runsAll{p}", R, ["runs"], "{:.0f}", "S", thousands=True)]
    S = ["pair60", "summary"]
    out += [entry(f"meanSet{p}", L, S + ["mean_set"], claim="S"), entry(f"nodesMean{p}", L, S + ["mean_nodes"], "{:.0f}", "S"), entry(f"bindingShare{p}", L, S + ["binding_share"], "{:.0f}", "S", scale=100), entry(f"missingCells{p}", L, S + ["missing_cells"], "{:.0f}", "S")]
    for m, word in (("last", "Last"), ("update", "Update"), ("raw", "Raw"), ("bound5", "Prev"), ("zero", "Zero"), ("trees", "Trees"), ("inverse", "Inverse"), ("twelve", "Twelve"), ("stale", "Stale"), ("bounded", "Bounded"), ("unbounded", "Free")):
        out.append(entry(f"score{word}{p}", D, [key, "means", "pair60", "methods", m, "score"], claim="C1"))
        out.append(entry(f"mae{word}{p}", D, [key, "means", "pair60", "methods", m, "mae"], "{:.2f}", "C1"))
    for m, word in (("noprice", "NoPrice"), ("inverse_fair", "Fair"), ("shiftmap", "Map"), ("limits_neither", "Neither"), ("limits_cut", "Cut"), ("limits_project", "Project"), ("fast", "Fast")):
        out.append(entry(f"score{word}{p}", R, ["methods", m, "score"], claim="C3"))
    for block, word in (("block1", "One"), ("block14", "Fourteen"), ("block30", "Thirty")):
        out += [entry(f"block{word}{p}Lo", D, [key, "robustness", block, "lo_pct"], claim="A4"), entry(f"block{word}{p}Hi", D, [key, "robustness", block, "hi_pct"], claim="A4")]
    out += [entry(f"noBestDays{p}", D, [key, "robustness", "without_10_best_days", "gain_pct"], claim="A4"), entry(f"medianDay{p}", D, [key, "robustness", "median_day_gain_pct"], claim="A4")]
    c = [key, "concentration"]
    out += [entry(f"topTenLast{p}", D, c + ["last", "top10pct_runs_share"], "{:.0f}", "C13", scale=100), entry(f"topTenUpdate{p}", D, c + ["update", "top10pct_runs_share"], "{:.0f}", "C13", scale=100), entry(f"missPenalty{p}", D, c + ["update_miss_penalty_share"], "{:.0f}", "C8", scale=100)]
    a = [key, "ages"]
    out += [entry(f"ageMedian{p}", D, a + ["age_median"], "{:.0f}", "F"), entry(f"ageShare{p}", D, a + ["share_age_9p5_to_65p5"], "{:.1f}", "F", scale=100), entry(f"ageMax{p}", D, a + ["age_max"], "{:.0f}", "F")]
    e = [key, "equal_price"]
    out += [entry(f"flatRuns{p}", D, e + ["flat_runs"], "{:.0f}", "C14", thousands=True), entry(f"flatPositive{p}", D, e + ["flat_with_positive"], "{:.0f}", "C14"), entry(f"spreadRuns{p}", D, e + ["spread_runs_known"], "{:.0f}", "C14", thousands=True),
            entry(f"spreadUnknown{p}", D, e + ["spread_unknown"], "{:.0f}", "S"), entry(f"flatNoRows{p}", D, e + ["flat_without_rows"], "{:.0f}", "C14", thousands=True)]
    b = [key, "labels"]
    out += [entry(f"pairsPositive{p}", D, b + ["pairs_positive"], "{:.0f}", "F", thousands=True), entry(f"bindingMean{p}", D, b + ["binding_pairs_per_binding_run_mean"], "{:.1f}", "F"), entry(f"multiShare{p}", D, b + ["elements_multi_contingency_share"], "{:.0f}", "F", scale=100)]
    m = [key, "means", "pair60"]
    out += [entry(f"zeroShare{p}", D, m + ["share_zero_labels"], "{:.1f}", "C8", scale=100), entry(f"unmonitored{p}", D, m + ["unmonitored_mass_share"], "{:.0f}", "C11", scale=100)]
    for word in ("monthsPositive", "monthsCount", "days"):
        out.append(entry(f"{word}{p}Count", F, [f"{word}{p}"], "{:.0f}", "C1"))
    out += [entry(f"monthMin{p}", F, [f"monthMin{p}"], claim="C1"), entry(f"monthMax{p}", F, [f"monthMax{p}"], claim="C1")]
    return out


def build():
    out = []
    for p, args in PERIODS.items():
        out += period(p, *args)
    out += [entry(w, F, [w], "{:.0f}", "C1") for w in ("daysTotal", "periodMonths", "calendarMonths", "blindPairsB", "blindRunsB", "blindSmallB", "blindRepeatRunsB", "leakDays")]
    out += [entry("blindSmallMaxB", F, ["blindSmallMaxB"], "{:.3f}", "C14"), entry("blindMedianB", F, ["blindMedianB"], "{:.2f}", "C14"), entry("exampleWidth", F, ["exampleWidth"], "{:.0f}", "A8")]
    out += [entry("edgeLow", F, ["edgeLowShare"], "{:.0f}", "L", scale=100), entry("edgeHigh", F, ["edgeHighShare"], "{:.0f}", "L", scale=100)]
    G, S2 = "v4_paper/derived.json", "v4_paper/limits_steps.json"
    out += [entry("devMin", G, ["development", "min"], "{:.0f}", "P"), entry("devMax", G, ["development", "max"], "{:.0f}", "P"), entry("keptShare", S2, ["kept_share"], "{:.0f}", "M", scale=100), entry("pairDays", S2, ["pair_days"], "{:.0f}", "M", thousands=True)]
    bp = ["year1", "blind_pair"]
    out += [entry("blindRunsY", D, bp + ["flat_runs"], "{:.0f}", "C14"), entry("blindPriceY", D, bp + ["price_max"], "{:.0f}", "C14"), entry("blindFactorY", D, bp + ["largest_shift_factor"], "{:.3f}", "C14"), entry("blindMedianY", D, bp + ["median_largest_all_pairs"], "{:.2f}", "C14")]
    ev = ["year1", "event"]
    out += [entry("eventPrice", D, ev + ["max_price"], "{:.0f}", "L", thousands=True), entry("eventPairs", D, ev + ["binding_pairs"], "{:.0f}", "L"), entry("eventMass", D, ev + ["day_mass_share"], "{:.1f}", "L", scale=100), entry("eventMonitored", D, ev + ["day_monitored_share"], "{:.0f}", "L", scale=100)]
    P, T, X, R, K = OLD["P"], OLD["T"], OLD["X"], OLD["R"], OLD["K"]
    out += [entry("textOnly", R, ["gain_text_only"], claim="R"), entry("lockedSameDays", R, ["gain_locked_same_days"], claim="R"), entry("sampleDays", R, ["days_text_only"], "{:.0f}", "R"), entry("noClip", R, ["no_clip_gain"], claim="R"),
            entry("rawFoldFlip", R, ["raw_without_fold_standardizing"], claim="R"), entry("unwritten", R, ["choices"], "{:.0f}", "R")]
    out += [entry("lmpSeconds", P, ["lmp_seconds_median"], "{:.0f}", "F"), entry("lmpWithinMinute", P, ["lmp_share_within_60s"], "{:.2f}", "F", scale=100), entry("shadowFiles", P, ["shadow_files"], "{:.0f}", "F", thousands=True), entry("shadowOutside", P, ["shadow_outside"], "{:.0f}", "F"), entry("lateFiles", P, ["lmp_later_than_60s"], "{:.0f}", "F")]
    out += [entry("fitSeconds", T, ["fit_seconds_mean"], "{:.1f}", "A9"), entry("runMicros", T, ["run_ms_mean"], "{:.0f}", "A9", scale=1000), entry("fitSecondsMax", T, ["fit_seconds_max"], "{:.1f}", "A9")]
    out += [entry("exampleGain", X, ["gain_pct"], claim="A8"), entry("exampleMaeLast", X, ["mae_last"], "{:.0f}", "A8"), entry("exampleMaeUpdate", X, ["mae_update"], "{:.0f}", "A8"), entry("exampleCover", X, ["coverage"], "{:.2f}", "A8"), entry("bothDirections", K, ["pairs_both_directions"], "{:.0f}", "F")]
    return out


if __name__ == "__main__":
    target = HERE.parent.parent / "pgai4e_v5" / "spec.json"
    spec = {"base": os.path.relpath(HERE.parent, target.parent), "output": "numbers.tex", "code_dirs": ["v4", "v5", "v4_paper", "v5_paper"], "numbers": build()}
    names = [n["name"] for n in spec["numbers"]]
    dupes = sorted({n for n in names if names.count(n) > 1})
    assert not dupes, dupes
    assert all(n.isalpha() for n in names), [n for n in names if not n.isalpha()]
    target.write_text(json.dumps(spec, indent=1))
    print(len(names), "numbers in spec")
