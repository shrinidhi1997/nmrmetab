"""Calibrate evidence fusion (match + shape + profile) on the standards.

Compares noisy-OR weightings with a regularised logistic model, using
leave-one-standard-out. Prints ranking quality (MRR, recall@n+2) and how many
false compounds exceed confidence 0.5 / 0.8. The best logistic coefficients
are written to src/nmrmetab/identify/fusion_model.json (used by default).
"""
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from standards_benchmark import STANDARDS  # noqa: E402

from nmrmetab.library import load_default_library  # noqa: E402

EXCLUDE = {"ACCTPY-20"}  # anomalous sample conditions
lib = load_default_library()
key_of = {c.id: c.group_key for c in lib}
FEATS = ["m", "s", "p", "s_cov", "s_shape", "p_support"]


def load():
    data = {}
    for f in sorted((Path(__file__).parent / "cache").glob("*.pkl")):
        if f.stem in EXCLUDE:
            continue
        res = pickle.loads(f.read_bytes())
        truth = {lib.search(t)[0].group_key for t in STANDARDS[f.stem][1]}
        frames = []
        for name, col, extra in (("match", "m", {}), ("shape", "s", {"coverage": "s_cov", "shape": "s_shape"}),
                                 ("profile", "p", {"cluster_support": "p_support"})):
            t = res.get(name)
            if t is None or t.empty:
                continue
            d = pd.DataFrame({"key": [key_of.get(i, i) for i in t["compound_id"]], col: t["confidence"].values})
            for src, dst in extra.items():
                d[dst] = t[src].values
            frames.append(d.groupby("key").max())
        df = pd.concat(frames, axis=1).fillna(0.0)
        for c in FEATS:
            if c not in df:
                df[c] = 0.0
        df = df.reset_index().rename(columns={"index": "key"})
        df["y"] = df["key"].isin(truth).astype(int)
        df = df[(df["m"] > 0) | (df["s"] > 0.2) | (df["p"] > 0)]
        data[f.stem] = (df, truth)
    return data


def metrics(score_fn, data, names):
    mrr, rec, fp5, fp8, tp8 = [], [], [], [], []
    for n in names:
        df, truth = data[n]
        sc = score_fn(df)
        order = df["key"].values[np.argsort(-sc)]
        ranks = [int(np.where(order == t)[0][0]) + 1 if t in order else 999 for t in truth]
        mrr.append(np.mean([1 / r for r in ranks]))
        rec.append(np.mean([r <= len(truth) + 2 for r in ranks]))
        fp5.append(int(((sc >= 0.5) & (df["y"] == 0)).sum()))
        fp8.append(int(((sc >= 0.8) & (df["y"] == 0)).sum()))
        tp8.append(int(((sc >= 0.8) & (df["y"] == 1)).sum()))
    return dict(mrr=np.mean(mrr), recall=np.mean(rec), fp_at_0_5=np.mean(fp5), fp_at_0_8=np.mean(fp8),
                tp_at_0_8=np.mean(tp8))


def noisy_or(wm, ws, wp):
    return lambda d: 1 - (1 - wm * d["m"].values) * (1 - ws * d["s"].values) * (1 - wp * d["p"].values)


def fit_logistic(data, names, C):
    X = pd.concat([data[n][0] for n in names])
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X[FEATS], X["y"])
    return m


def main():
    data = load()
    names = list(data)
    print("standards:", names)
    print("current default noisy-OR:", metrics(noisy_or(1.0, 0.5, 0.3), data, names))
    best = max(itertools.product([0.6, 0.8, 1.0], [0.0, 0.3, 0.5, 0.8], [0.0, 0.3, 0.6]),
               key=lambda w: metrics(noisy_or(*w), data, names)["mrr"])
    print("best noisy-OR weights", best, metrics(noisy_or(*best), data, names))
    for C in (0.1, 0.3, 1.0, 3.0):
        loo = []
        for held in names:
            m = fit_logistic(data, [n for n in names if n != held], C)
            loo.append(metrics(lambda d: m.predict_proba(d[FEATS])[:, 1], data, [held]))
        agg = pd.DataFrame(loo).mean().round(3).to_dict()
        print(f"logistic C={C} leave-one-out:", agg)
    C = 0.3
    m = fit_logistic(data, names, C)
    model = {"features": FEATS, "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
             "C": C, "trained_on": names,
             "note": "class_weight=balanced logistic regression on standard mixtures (benchmarks/tune_fusion.py)"}
    out = Path(__file__).parents[1] / "src" / "nmrmetab" / "data" / "fusion_model.json"
    out.write_text(json.dumps(model, indent=1))
    print("wrote", out, dict(zip(FEATS, np.round(m.coef_[0], 3))), round(m.intercept_[0], 3))


if __name__ == "__main__":
    main()
