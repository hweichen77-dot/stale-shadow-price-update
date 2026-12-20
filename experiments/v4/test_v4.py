import sys

import numpy as np
import pandas as pd

from core import Ridge, availability, changes, day_design, estimates, evaluate, prepare, quantile
from data import Panel, label_matrix, load_dev, scheduled_post


def synthetic(days=10, seed=0):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-01 06:00", periods=days * 288, freq="5min", tz="UTC")
    theta = np.maximum(0, np.cumsum(rng.normal(0, 4, (len(times), 4)), axis=0) % 120 - 60)
    shift = rng.uniform(-1, 1, (25, 4))
    nodes = np.array(["HB_BUSAVG", "HB_HOUSTON", "HB_PAN", "HB_SOUTH", "HB_WEST", "LZ_AEN", "LZ_CPS", "LZ_HOUSTON", "LZ_LCRA", "LZ_NORTH", "LZ_RAYBN",
                      "LZ_SOUTH", "LZ_WEST"] + [f"N{i}" for i in range(12)])
    prices = 30 + rng.normal(0, 5, (len(times), 1)) - theta @ shift.T
    rows = [{"time": t, "element": f"E{j}", "contingency": "C", "pair": f"E{j}|C", "price": theta[i, j], "cap": 3500.0} for i, t in enumerate(times) for j in range(4)]
    return Panel(times, prices, nodes, pd.DataFrame(rows), scheduled_post(times), np.ones(len(times), bool))


def test_schedule():
    stamps = pd.DatetimeIndex(["2024-06-01 12:00:20", "2024-06-01 12:59:50"]).tz_localize("US/Central").tz_convert("UTC")
    posted = scheduled_post(stamps).tz_convert("US/Central")
    assert [p.strftime("%H:%M") for p in posted] == ["13:05", "13:05"]


def test_availability_is_causal(panel):
    count, last = availability(panel)
    index = np.arange(len(count))
    use = last >= 0
    assert (last[use] < index[use]).all()
    assert (panel.posted.asi8[last[use]] <= panel.times.asi8[use]).all()
    age = (panel.times.asi8[use] - panel.times.asi8[last[use]]) / 6e10
    assert 30 < np.median(age) < 45 and age.min() > 5, (np.median(age), age.min())


def test_no_future_leak(panel):
    names, theta, caps = label_matrix(panel, "pair")
    info = prepare(panel)
    date = pd.unique(panel.local_day)[8]
    pos = np.where(panel.local_day == date)[0]
    day = day_design(panel, theta, caps, info, pos)
    _, base = estimates(panel, theta, info, day, heavy=False)
    cut = pos[len(pos) // 2]
    corrupted = theta.copy()
    hidden = panel.posted.asi8 > panel.times.asi8[cut]
    corrupted[hidden] += 777.0
    prices = panel.prices.copy()
    prices[cut + 1:] *= -3.0
    other = Panel(panel.times, prices, panel.nodes, panel.labels, panel.posted, panel.known)
    info2 = prepare(other)
    day2 = day_design(other, corrupted, caps, info2, pos)
    assert (day2.chosen == day.chosen).all() and (day2.rows == day.rows).all()
    _, again = estimates(other, corrupted, info2, day2, heavy=False)
    upto = pos <= cut
    for name in base:
        if name == "bound5":
            continue
        assert np.allclose(base[name][1][upto], again[name][1][upto]), name
    hidden_rows = panel.posted.asi8[day.rows] > panel.times.asi8[pos[0]]
    assert not hidden_rows.any()


def test_folds_hold_out_whole_days():
    rng = np.random.default_rng(1)
    x, folds = rng.normal(size=(400, 6)), np.repeat(np.arange(4), 100)
    y = x @ rng.normal(size=(6, 2)) + rng.normal(size=(400, 2))
    model = Ridge(x, y, folds)
    y2 = y.copy()
    y2[folds == 2] += 50
    other = Ridge(x, y2, folds)
    same = model.choice == other.choice
    assert np.allclose(model.oof[folds == 2][:, same], other.oof[folds == 2][:, same])


def test_blend_never_worse_in_sample():
    from core import blend
    rng = np.random.default_rng(3)
    truth, anchor, change = rng.gamma(1, 20, (300, 5)), rng.gamma(1, 20, (300, 5)), rng.normal(0, 30, (300, 5))
    rows, _ = blend(truth, (anchor, anchor[:10]), change, change[:10], np.full(5, 3500.0))
    assert (np.abs(truth - rows).mean(axis=0) <= np.abs(truth - anchor).mean(axis=0) + 1e-12).all() and (rows >= 0).all()


def test_svd_fallback():
    import core
    a = np.random.default_rng(5).normal(size=(40, 12))
    original = core.np.linalg.svd

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("forced")

    core.np.linalg.svd = broken
    try:
        u, s, vt = core.stable_svd(a)
    finally:
        core.np.linalg.svd = original
    assert np.allclose((u * s) @ vt, a) and np.allclose(s, original(a, compute_uv=False))


def test_quantile():
    assert quantile(np.arange(1, 100)[:, None])[0] == 90
    assert quantile(np.arange(1, 6)[:, None])[0] == 5


def test_update_recovers_linear_truth(panel):
    days = evaluate(panel)
    update = np.mean([d["methods"]["update"]["mae"].mean() for d in days])
    last = np.mean([d["methods"]["last"]["mae"].mean() for d in days])
    stale = np.mean([d["methods"]["stale"]["mae"].mean() for d in days])
    assert update < 0.2 * last and stale > 0.7 * last


def test_missing_prices_use_reference_change():
    prices = np.array([[10.0, 5.0], [14.0, np.nan]])
    assert changes(prices, 0, np.array([0, 1]), np.array([1]), np.array([0])).tolist() == [[4.0, 4.0]]


def test_dev_pairs():
    panel = load_dev("2024-08")
    assert panel.times.is_monotonic_increasing and panel.times.is_unique
    assert not panel.labels.duplicated(["time", "pair"]).any() or panel.labels.groupby(["time", "pair"])["price"].nunique().max() <= 2
    test_availability_is_causal(panel)


def main():
    panel = synthetic()
    test_schedule()
    test_availability_is_causal(panel)
    test_no_future_leak(panel)
    test_folds_hold_out_whole_days()
    test_quantile()
    test_svd_fallback()
    test_blend_never_worse_in_sample()
    test_missing_prices_use_reference_change()
    test_update_recovers_linear_truth(panel)
    print("synthetic checks pass")
    if len(sys.argv) > 1:
        test_dev_pairs()
        print("development data checks pass")


if __name__ == "__main__":
    main()
