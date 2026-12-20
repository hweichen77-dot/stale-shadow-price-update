import numpy as np

REPS, SEED, BLOCK_DAYS = 20000, 4242, 7
PRIMARY = ("update", "last")
SECONDARY = (("update", "unbounded"), ("update", "twelve"), ("update", "stale"), ("update", "raw"))


def daily_totals(days, method, key="score", mask=None):
    sums, counts = [], []
    for d in days:
        keep = d["known"] if mask is None else d["known"] & d[mask]
        sums.append(d["methods"][method][key][keep].sum())
        counts.append(keep.sum())
    return np.array(sums), np.array(counts)


def block_indices(n, rng):
    blocks = int(np.ceil(n / BLOCK_DAYS))
    starts = rng.integers(0, n, size=(REPS, blocks))
    return ((starts[:, :, None] + np.arange(BLOCK_DAYS)) % n).reshape(REPS, -1)[:, :n]


def relative_gain(days, method, base, key="score", mask=None, seed=SEED):
    a, _ = daily_totals(days, method, key, mask)
    b, _ = daily_totals(days, base, key, mask)
    point = 1 - a.sum() / b.sum()
    index = block_indices(len(a), np.random.default_rng(seed))
    draws = 1 - a[index].sum(axis=1) / b[index].sum(axis=1)
    p = min(1.0, 2 * min((1 + (draws <= 0).sum()) / (REPS + 1), (1 + (draws >= 0).sum()) / (REPS + 1)))
    return {"gain_pct": 100 * float(point), "lo_pct": 100 * float(np.percentile(draws, 2.5)), "hi_pct": 100 * float(np.percentile(draws, 97.5)), "p": float(p)}


def holm(pvalues):
    order = np.argsort(pvalues)
    out, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvalues[i] * (len(pvalues) - rank)))
        out[i] = running
    return out.tolist()


def monthly(days, method, base, key="score"):
    months = sorted({d["date"][:7] for d in days})
    out = {}
    for m in months:
        sub = [d for d in days if d["date"][:7] == m]
        a, b = daily_totals(sub, method, key)[0].sum(), daily_totals(sub, base, key)[0].sum()
        out[m] = 100 * float(1 - a / b)
    return out


def report(days):
    out = {"primary": relative_gain(days, *PRIMARY), "secondary": {f"{a}_vs_{b}": relative_gain(days, a, b) for a, b in SECONDARY}}
    for value, adjusted in zip(out["secondary"].values(), holm([v["p"] for v in out["secondary"].values()])):
        value["p_holm"] = adjusted
    out["descriptive"] = {"primary_mae": relative_gain(days, *PRIMARY, key="mae"), "primary_binding": relative_gain(days, *PRIMARY, mask="binding"),
                          "bound5": relative_gain(days, "bound5", "last"), "others": {m: relative_gain(days, m, "last") for m in days[0]["methods"] if m not in ("last", "update", "bound5")},
                          "monthly": monthly(days, *PRIMARY), "monthly_bound5": monthly(days, "bound5", "last")}
    out["descriptive"]["months_positive"] = int(sum(v > 0 for v in out["descriptive"]["monthly"].values()))
    return out


def self_check():
    rng = np.random.default_rng(0)
    fake = []
    for k in range(60):
        base = rng.gamma(2, 50, 288)
        fake.append({"date": f"2024-{1 + k // 30:02d}-{1 + k % 30:02d}", "known": np.ones(288, bool), "binding": rng.random(288) < 0.5,
                     "methods": {"a": {"score": 0.8 * base}, "b": {"score": base}, "c": {"score": rng.permutation(base)}}})
    good = relative_gain(fake, "a", "b")
    assert abs(good["gain_pct"] - 20) < 1e-9 and good["p"] < 0.001 and abs(good["lo_pct"] - 20) < 1e-6
    same = relative_gain(fake, "c", "b")
    assert abs(same["gain_pct"]) < 1e-9
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


if __name__ == "__main__":
    self_check()
    print("statistics checks pass")
