"""Evidence fusion: combine 1D peak matching, 1D profiling, 2D (HSQC/TOCSY)
and in-house standards into one confidence and a Metabolomics Standards
Initiative (MSI) identification level.

Default (``method="calibrated"``): the 1D evidence (peak matching, spectral
shape, profiling) is combined by a logistic model calibrated on standard
mixtures of known composition (``data/fusion_model.json``), so a confidence of
0.8 means roughly an 80 % chance of being right on such data; 2D evidence is
then added by noisy-OR. Alternative ``method="noisy_or"``:
Confidence = 1 - prod(1 - w_i * c_i) over available evidence (noisy-OR):
independent lines of evidence reinforce each other, one strong line is
enough for a high score, and missing evidence does not penalise.

MSI levels (Sumner et al. 2007):
  1  identified: matches an in-house authentic standard measured on the same
     instrument with >= 2 orthogonal evidences (e.g. 1D + 2D)
  2  putatively annotated: library match with high confidence
  3  putatively characterised class: partial / low confidence match
  4  unknown
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {"match": 1.0, "shape": 0.5, "profile": 0.3, "hsqc": 0.8, "tocsy": 0.6, "stocsy": 0.5}
# match is the primary identifier; profiling mainly quantifies and adds support
# (weights from benchmarks/tune_match.py on standard mixtures)


_MODEL = None


def fusion_model() -> dict | None:
    """Calibrated logistic fusion model (benchmarks/tune_fusion.py)."""
    global _MODEL
    if _MODEL is None:
        import json
        from importlib import resources
        try:
            _MODEL = json.loads((resources.files("nmrmetab") / "data" / "fusion_model.json").read_text())
        except Exception:
            _MODEL = {}
    return _MODEL or None


def _calibrated(d: dict, model: dict) -> float:
    vals = {"m": d.get("match_confidence", 0.0), "s": d.get("shape_confidence", 0.0),
            "p": d.get("profile_confidence", 0.0), "s_cov": d.get("_s_cov", 0.0),
            "s_shape": d.get("_s_shape", 0.0), "p_support": d.get("_p_support", 0.0)}
    z = model["intercept"] + sum(c * vals.get(f, 0.0) for f, c in zip(model["features"], model["coef"]))
    return float(1 / (1 + np.exp(-z)))


def fuse(results: dict[str, pd.DataFrame], weights: dict | None = None,
         in_house_ids: set | None = None, high: float = 0.8, medium: float = 0.5,
         method: str = "calibrated") -> pd.DataFrame:
    """``results`` maps evidence name -> table with ``compound`` and ``confidence``
    (and optionally ``compound_id``, ``conc_mM``)."""
    w = dict(DEFAULT_WEIGHTS)
    w.update(weights or {})
    rows: dict[str, dict] = {}
    for name, df in results.items():
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            key = str(r["compound"]).lower()
            d = rows.setdefault(key, {"compound": r["compound"],
                                      "compound_id": r.get("compound_id", ""),
                                      "ecoli": r.get("ecoli", False)})
            d[f"{name}_confidence"] = max(float(r["confidence"]), d.get(f"{name}_confidence", 0.0))
            if name == "shape":
                d["_s_cov"], d["_s_shape"] = float(r.get("coverage", 0)), float(r.get("shape", 0))
            if name == "profile":
                d["_p_support"] = float(r.get("cluster_support", 0))
            for extra in ("conc_mM", "amplitude_per_H"):
                if extra in r and pd.notna(r[extra]):
                    d[extra] = float(r[extra])
    present = {k for k, v in results.items() if v is not None and not v.empty}
    have_all = {"match", "shape", "profile"} <= present
    out = []
    for d in rows.values():
        ev = {k[:-11]: v for k, v in d.items() if k.endswith("_confidence")}
        # the calibrated model needs all three 1D methods; otherwise fall back to noisy-OR
        model = fusion_model() if (method == "calibrated" and have_all) else None
        if model and any(k in ev for k in ("match", "shape", "profile")):
            # calibrated 1D probability, then 2D evidence added by noisy-OR
            p = 1 - _calibrated(d, model)
            for k, v in ev.items():
                if k not in ("match", "shape", "profile"):
                    p *= 1 - w.get(k, 0.5) * v
        else:
            p = 1.0
            for k, v in ev.items():
                p *= 1 - w.get(k, 0.5) * v
        conf = 1 - p
        n_ev = sum(1 for v in ev.values() if v >= medium)
        orth = len({"1d" if k in ("match", "profile", "shape") else "2d" if k in ("hsqc", "tocsy") else k
                    for k, v in ev.items() if v >= medium})
        if in_house_ids and d.get("compound_id") in in_house_ids and orth >= 2:
            level = 1
        elif conf >= high:
            level = 2
        elif conf >= medium:
            level = 3
        else:
            level = 4
        d.update(confidence=round(conf, 4), n_evidence=n_ev, orthogonal=orth, msi_level=level,
                 category="high" if conf >= high else "medium" if conf >= medium else "low")
        out.append(d)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    return df.sort_values("confidence", ascending=False).reset_index(drop=True)
