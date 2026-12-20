import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PERIODS = {"Y": ("confirm", "year1", "year1"), "A": ("ext_a", "ext_a", "a"), "B": ("ext_b", "ext_b", "b"), "C": ("ext_c", "ext_c", "c")}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load():
    derived = json.loads((HERE / "derived5.json").read_text())
    out = {}
    for p, (locked, report, key) in PERIODS.items():
        out[p] = {"L": json.loads((ROOT / "v4" / f"{locked}_results.json").read_text()), "R": json.loads((ROOT / "v5" / f"{report}_report.json").read_text()), "D": derived[key]}
    return out


def excludes_zero(t):
    return t["lo_pct"] > 0 or t["hi_pct"] < 0


def check(data):
    facts = {}
    months = {}
    for p, d in data.items():
        L, R, D = d["L"]["pair60"], d["R"], d["D"]
        primary = L["tests"]["primary"]
        assert primary["lo_pct"] > 0
        assert abs(primary["gain_pct"] - R["gain_vs_last"]["update"]["gain_pct"]) < 1e-9
        assert R["worst_gap_to_locked"] < 1e-6
        monthly = L["tests"]["descriptive"]["monthly"]
        assert all(v > 0 for v in monthly.values())
        months.update({f"{p}:{k}": v for k, v in monthly.items()})
        low = min(monthly, key=monthly.get)
        high = max(monthly, key=monthly.get)
        facts[f"monthsPositive{p}"] = sum(v > 0 for v in monthly.values())
        facts[f"monthsCount{p}"] = len(monthly)
        facts[f"monthMin{p}"] = monthly[low]
        facts[f"monthMax{p}"] = monthly[high]
        facts[f"monthMinName{p}"] = MONTH_NAMES[int(low[5:]) - 1] + " " + low[:4]
        facts[f"monthMaxName{p}"] = MONTH_NAMES[int(high[5:]) - 1] + " " + high[:4]
        assert R["days_better"] == D["robustness"]["days_better"]
        sec = R["secondary"]
        for name in ("noprice", "inverse_fair", "limits_neither"):
            assert sec[name]["lo_pct"] > 0
        assert sec["shiftmap"]["lo_pct"] < 0 < sec["shiftmap"]["hi_pct"]
        assert sec["raw"]["gain_pct"] < 0
        gain = R["gain_vs_last"]
        assert gain["inverse"]["lo_pct"] < 0
        assert -2 < gain["noprice"]["lo_pct"] and gain["noprice"]["hi_pct"] < 2
        others = L["tests"]["descriptive"]["others"]
        assert -3 < others["stale"]["lo_pct"] and others["stale"]["hi_pct"] < 3
        assert others["twelve"]["hi_pct"] < 10
        assert gain["prevrun"]["lo_pct"] > gain["update"]["hi_pct"]
        c = R["contrasts"]
        for name in ("cut_vs_neither", "project_vs_neither", "fast_vs_prevrun", "update_vs_limits_project", "update_vs_inverse", "update_vs_unbounded"):
            assert c[name]["score"]["lo_pct"] > 0
        assert c["crossfit_vs_update"]["score"]["lo_pct"] > -1
        upd, last = R["methods"]["update"], R["methods"]["last"]
        assert upd["active"]["cover"]["hi"] < 0.90
        assert upd["top1"]["value"] > last["top1"]["value"]
        assert upd["recall"]["value"] > last["recall"]["value"] and upd["precision"]["value"] < last["precision"]["value"]
        assert R["market"]["lo_pct"] > 0
        bp = R["by_pair"]
        assert bp["median_gain_pct"] > 0 and bp["share_improved"] > 0.5 and bp["without_ten_pct"] > 0
        ph = R["physics"]
        assert ph["level_seen"]["median_day"] > ph["level_all"]["median_day"] and ph["change_seen"]["median_day"] > ph["change_all"]["median_day"]
        assert ph["rank_nodes"] > 2 * ph["rank_twelve"] and ph["contrast_nodes"] > 10 * ph["contrast_twelve"]
        for block in ("block1", "block14", "block30"):
            assert D["robustness"][block]["lo_pct"] > 0
        facts[f"days{p}"] = R["days"]
        assert gain["inverse"]["gain_pct"] < 0
        for b in D["age_curve"]["pair60"]["bins"]:
            assert b["update"] < b["last"]
        ep = D["equal_price"]
        assert ep["spread_known_with_positive"] == ep["spread_runs_known"]
    assert all(excludes_zero(data[p]["R"]["secondary"][n]) for p in "B" for n in ("noprice", "inverse_fair", "limits_neither", "raw"))
    assert all(data["B"]["R"]["secondary"][n]["p_holm"] < 0.05 for n in ("noprice", "inverse_fair", "limits_neither", "raw"))
    assert data["B"]["R"]["secondary"]["shiftmap"]["p_holm"] > 0.05
    assert data["B"]["L"]["pair60"]["tests"]["primary"]["p"] < 0.001
    for p in "YAC":
        raw = data[p]["R"]["secondary"]["raw"]
        assert raw["lo_pct"] < 0 < raw["hi_pct"]
    assert data["B"]["R"]["secondary"]["raw"]["hi_pct"] < 0
    assert data["B"]["R"]["gain_vs_last"]["inverse"]["hi_pct"] < 0
    for p in "YAC":
        inv = data[p]["R"]["gain_vs_last"]["inverse"]
        assert inv["lo_pct"] < 0 < inv["hi_pct"]
    for p in "YAB":
        f1 = data[p]["R"]["f1_update_minus_last"]
        assert f1["hi"] < 0
    f1 = data["C"]["R"]["f1_update_minus_last"]
    assert f1["lo"] < 0 < f1["hi"]
    cut = {p: data[p]["R"]["contrasts"]["update_vs_limits_cut"]["score"] for p in data}
    assert cut["A"]["lo_pct"] < 0 < cut["A"]["hi_pct"] and cut["Y"]["lo_pct"] > 0 and cut["B"]["lo_pct"] > 0
    assert data["C"]["D"]["means"]["pair60"]["unmonitored_mass_share"] > data["Y"]["D"]["means"]["pair60"]["unmonitored_mass_share"]
    assert all(data[p]["R"]["gain_vs_last"]["crossfit"]["gain_pct"] >= data[p]["R"]["gain_vs_last"]["update"]["gain_pct"] - 1 for p in data)
    facts["daysTotal"] = sum(facts[f"days{p}"] for p in data)
    facts["periodMonths"] = len(months)
    facts["calendarMonths"] = len({k.split(":")[1] for k in months})
    assert facts["daysTotal"] == 790 and facts["calendarMonths"] == 26
    blind = data["B"]["D"]["blind_pairs"]
    facts["blindPairsB"] = len(blind)
    facts["blindRunsB"] = sum(v["flat_runs"] for v in blind.values())
    assert facts["blindRunsB"] <= data["B"]["D"]["equal_price"]["flat_with_positive"]
    small = [v for v in blind.values() if v["largest_shift_factor"] < 0.03]
    facts["blindSmallB"] = len(small)
    facts["blindSmallMaxB"] = max(v["largest_shift_factor"] for v in small)
    facts["blindMedianB"] = min(v["median_largest_all_pairs"] for v in blind.values())
    hh = blind["HHGTOM_1|BASE CASE"]
    facts["blindRepeatRunsB"] = hh["flat_runs"]
    example = json.loads((ROOT / "v4_paper" / "example_day.json").read_text())
    widths = [hi - lo for lo, hi in zip(example["lo"], example["hi"]) if hi > 50]
    facts["exampleWidth"] = sorted(widths)[len(widths) // 2]
    assert facts["exampleWidth"] < 0.01 * example["cap"]
    steps = json.loads((ROOT / "v4_paper" / "limits_steps.json").read_text())
    facts["edgeLowShare"] = steps["edge_low"] / steps["pair_days"]
    facts["edgeHighShare"] = steps["edge_high"] / steps["pair_days"]
    assert abs(facts["edgeLowShare"] + facts["edgeHighShare"] - steps["edge_share"]) < 1e-9
    assert data["Y"]["D"]["blind_pair"]["flat_runs"] > 0
    r2 = json.loads((HERE / "r2_checks.json").read_text())
    assert all(r2[p]["max_price_minus_cap"] <= 0 and r2[p]["min_price"] >= 0 for p in ("year1", "a", "b", "c"))
    assert r2["b"]["blind_union"] == r2["b"]["blind_sum"] == facts["blindRunsB"]
    assert r2["b"]["hh_flat_runs"] == facts["blindRepeatRunsB"]
    assert r2["b"]["flat_positive_runs"] == data["B"]["D"]["equal_price"]["flat_with_positive"]
    year1 = r2["year1"]
    assert year1["flat_positive_runs"] == data["Y"]["D"]["equal_price"]["flat_with_positive"]
    assert year1["flat_positive_total_above_1"] == year1["hh_flat_runs"] == data["Y"]["D"]["blind_pair"]["flat_runs"] and year1["hh_flat_only_positive"]
    assert r2["leak"]["max_change"] == 0
    facts["leakDays"] = r2["leak"]["days"]
    core_text = (ROOT / "v4" / "core.py").read_text()
    alpha = float(re.search(r"^ALPHA, FIT_DAYS, MIN_BINDING, MAX_SET = ([0-9.]+),", core_text, re.M).group(1))
    assert abs(2 / alpha - 20) < 1e-9 and "(hi - lo) + (2 / ALPHA) * np.maximum(lo - truth, 0) + (2 / ALPHA) * np.maximum(truth - hi, 0)" in core_text
    assert all(data[p]["R"]["methods"]["last"]["f1"]["value"] > data[p]["R"]["methods"]["update"]["f1"]["value"] for p in data)
    return facts


if __name__ == "__main__":
    facts = check(load())
    (HERE / "claims5.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))
