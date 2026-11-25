"""Evaluate evidence-fusion rules on cached identification results.

Run ``standards_benchmark.py --cache`` first; this script then scores alternative
ways of combining peak-matching and profiling confidences without re-fitting.
"""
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


def canon(name):
    return lib.search(name)[0].group_key


RULES = {
    "noisy_or": lambda m, p: 1 - (1 - 0.6 * m) * (1 - 0.8 * p),
    "product": lambda m, p: np.sqrt(m * p),
    "prof_x_match": lambda m, p: p * (0.4 + 0.6 * m),
    "mean": lambda m, p: 0.5 * m + 0.5 * p,
    "max_m_gate": lambda m, p: np.where(p > 0, p * (0.4 + 0.6 * m), 0.5 * m),
    "match_only": lambda m, p: m,
    "profile_only": lambda m, p: p,
}


def evaluate(cache_dir):
    out = []
    for f in sorted(Path(cache_dir).glob("*.pkl")):
        name = f.stem
        res = pickle.loads(f.read_bytes())
        truth = {canon(t) for t in STANDARDS[name][1]}
        mm, pr = res["match"], res["profile"]
        df = pd.DataFrame({"key": [key_of.get(i, i) for i in mm["compound_id"]],
                           "m": mm["confidence"].values})
        pf = pd.DataFrame({"key": [key_of.get(i, i) for i in pr["compound_id"]], "p": pr["confidence"].values})
        df = df.merge(pf, on="key", how="outer").fillna(0.0)
        df = df.groupby("key").max().reset_index()
        for rule, fn in RULES.items():
            sc = fn(df["m"].values, df["p"].values)
            order = df["key"].values[np.argsort(-sc)]
            ranks = [int(np.where(order == t)[0][0]) + 1 if t in order else 999 for t in truth]
            n = len(truth)
            out.append({"standard": name, "rule": rule, "recall@n+2": np.mean([r <= n + 2 for r in ranks]),
                        "mean_rank": np.mean(ranks), "mrr": np.mean([1 / r for r in ranks])})
    t = pd.DataFrame(out)
    print(t.pivot(index="standard", columns="rule", values="recall@n+2").round(2))
    print(t.groupby("rule")[["recall@n+2", "mrr"]].mean().sort_values("mrr", ascending=False).round(3))


if __name__ == "__main__":
    evaluate(Path(__file__).parent / "cache")
