"""Grid-search peak-matching score weights + fusion rule on cached results
(leave-one-standard-out to avoid fitting the weights to a single mixture)."""
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from standards_benchmark import STANDARDS  # noqa: E402

from nmrmetab.library import load_default_library  # noqa: E402

lib = load_default_library()
key_of = {c.id: c.group_key for c in lib}
data = {}
for f in sorted((Path(__file__).parent / "cache").glob("*.pkl")):
    res = pickle.loads(f.read_bytes())
    truth = {lib.search(t)[0].group_key for t in STANDARDS[f.stem][1]}
    mm = res["match"].copy()
    mm["key"] = [key_of.get(i, i) for i in mm["compound_id"]]
    pr = res["profile"]
    pmap = dict(zip([key_of.get(i, i) for i in pr["compound_id"]], pr["confidence"]))
    mm["p"] = mm["key"].map(pmap).fillna(0.0)
    data[f.stem] = (mm, truth)


def score(mm, w, b, pw):
    base = (w[0] * mm["coverage"] + w[1] * mm["shift_score"] + w[2] * mm["ratio_score"]
            + w[3] * mm["uniqueness"]) / sum(w)
    m = base * (1 - b ** mm["information"])
    return 1 - (1 - m) * (1 - pw * mm["p"])


def mrr(params, names):
    vals, rec = [], []
    for n in names:
        mm, truth = data[n]
        sc = score(mm, *params)
        order = mm["key"].values[np.argsort(-sc.values)]
        seen, uniq = set(), []
        for k in order:
            if k not in seen:
                seen.add(k); uniq.append(k)
        ranks = [uniq.index(t) + 1 if t in uniq else 999 for t in truth]
        vals.append(np.mean([1 / r for r in ranks]))
        rec.append(np.mean([r <= len(truth) + 2 for r in ranks]))
    return float(np.mean(vals)), float(np.mean(rec))


grid_w = [(c, s, r, u) for c in (0.2, 0.4, 0.6) for s in (0.1, 0.2, 0.4) for r in (0.0, 0.1, 0.2, 0.4)
          for u in (0.0, 0.2, 0.4)]
grid = list(itertools.product(grid_w, (0.3, 0.55, 0.75, 0.9), (0.0, 0.2, 0.4, 0.6)))
names = list(data)
print("current default:", mrr(((0.4, 0.2, 0.2, 0.2), 0.55, 0.0), names))
best = sorted(grid, key=lambda p: -mrr(p, names)[0])[:5]
for p in best:
    print(p, mrr(p, names))
# leave-one-out check of the best setting
for held in names:
    train = [n for n in names if n != held]
    bp = max(grid, key=lambda p: mrr(p, train)[0])
    print(f"held out {held}: chosen {bp} -> test MRR/recall {mrr(bp, [held])}")
