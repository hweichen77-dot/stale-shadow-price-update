import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v5_paper"))
from assert5 import check, load


def locked_gain(data, p, key, *path):
    block = data[p]["L"][key]["tests"]
    for step in path:
        block = block[step]
    return block


def check_v4(data):
    facts = {}
    trees = {p: locked_gain(data, p, "pair60", "descriptive", "others", "trees") for p in data}
    update = {p: locked_gain(data, p, "pair60", "primary") for p in data}
    for p in data:
        assert trees[p]["hi_pct"] < update[p]["lo_pct"], p
    assert min(trees, key=lambda p: trees[p]["gain_pct"]) == "B" and max(trees, key=lambda p: trees[p]["gain_pct"]) == "Y"
    assert min(update, key=lambda p: update[p]["gain_pct"]) == "B" and max(update, key=lambda p: update[p]["gain_pct"]) == "C"
    assert max(t["gain_pct"] for t in trees.values()) < min(u["gain_pct"] for u in update.values())
    core = (ROOT / "v4" / "core.py").read_text()
    for snippet in ('target, forest = truth - anchor[0], np.zeros_like(anchor[0])',
                    'settings = dict(n_estimators=60, min_samples_leaf=2, max_features=0.3, n_jobs=1, random_state=0)',
                    'ExtraTreesRegressor(**settings).fit(x_rows[~held], target[~held])',
                    'out["trees"] = blend(truth, anchor, forest, model.predict(x_pos).reshape(len(pos), -1), caps)',
                    'model = Ridge(x_rows, truth - anchor[0], folds)'):
        assert snippet in core, snippet
    facts["treesBelowUpdateEveryPeriod"] = True

    for p in "YB":
        sec = data[p]["L"]["pair60"]["tests"]["secondary"]
        for name in ("update_vs_stale", "update_vs_twelve"):
            assert sec[name]["lo_pct"] > 0, (p, name)
        rep = data[p]["R"]["secondary"]
        for name in ("limits_neither", "inverse_fair"):
            assert rep[name]["lo_pct"] > 0, (p, name)
        assert rep["shiftmap"]["lo_pct"] < 0 < rep["shiftmap"]["hi_pct"], p
    raw_report, raw_locked = data["Y"]["R"]["secondary"]["raw"], data["Y"]["L"]["pair60"]["tests"]["secondary"]["update_vs_raw"]
    assert all(abs(raw_report[k] - raw_locked[k]) < 1e-9 for k in ("gain_pct", "lo_pct", "hi_pct")), (raw_report, raw_locked)
    assert data["Y"]["L"]["pair60"]["tests"]["secondary"]["update_vs_raw"]["p_holm"] > 0.05

    ages = data["Y"]["D"]["ages"]
    assert ages["share_age_9p5_to_65p5"] > 0.99
    facts["ageShareY"] = ages["share_age_9p5_to_65p5"]

    for p in data:
        for key in ("pair20", "element60", "element20"):
            assert locked_gain(data, p, key, "primary")["lo_pct"] > 0, (p, key)
    neither = {p: data[p]["R"]["secondary"]["limits_neither"]["gain_pct"] for p in "YB"}
    assert all(15 < v < 25 for v in neither.values()), neither

    for p in data:
        bins = data[p]["D"]["age_curve"]["pair60"]["bins"]
        assert bins[-1]["to"] == 70 and all(b["update"] < b["last"] for b in bins), p
        assert all(x["last"] < y["last"] for x, y in zip(bins, bins[1:])), p
    facts["updateBelowLastEveryAgeGroupTo70"] = True
    late = json.loads((HERE / "paper_checks.json").read_text())
    for p in "YABC":
        assert all(v == 0 for v in late[p]["pair_labels_above_window_cap"].values()), p
    facts["noPairLabelAboveWindowCap"] = True
    assert late["Y"]["late_runs"] == 12
    for p in "YABC":
        for k in ("gain_pct", "lo_pct", "hi_pct"):
            assert round(late[p]["all"][k], 1) == round(late[p]["without_late"][k], 1), (p, k)
    facts["lateRunsChangeNothingAtOneDecimal"] = True
    return facts


if __name__ == "__main__":
    data = load()
    check(data)
    facts = check_v4(data)
    (HERE / "claims6.json").write_text(json.dumps(facts, indent=1))
    print("assert5 and assert6 pass", json.dumps(facts))
