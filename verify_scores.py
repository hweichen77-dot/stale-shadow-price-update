import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PERIODS = {"year1": "confirm", "a": "ext_a", "b": "ext_b", "c": "ext_c"}
for period, prefix in PERIODS.items():
    results = json.loads((HERE / "experiments" / "v4" / f"{prefix}_results.json").read_text())
    for name in ("pair60", "pair20", "element60", "element20"):
        data = np.load(HERE / "scores" / f"{period}_{name}.npz")
        known = data["known"]
        gain = 100 * (1 - data["update_score"][known].sum(dtype=float) / data["last_score"][known].sum(dtype=float))
        locked = results[name]["tests"]["primary"]["gain_pct"]
        assert abs(gain - locked) < 1e-3, (period, name, gain, locked)
        print(period, name, round(gain, 3))
