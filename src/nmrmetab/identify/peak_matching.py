"""Classic peak-list matching against the reference library.

Each library compound is scored from the experimental peak list by:

* ``coverage``      fraction of the compound's protons (sum nH) whose
  cluster is found (a cluster is found when >= ``min_line_fraction`` of its
  multiplet intensity has an experimental peak within ``line_tol`` after the
  best cluster shift within the cluster's tolerance)
* ``shift_score``   mean Gaussian score of the cluster shift errors
* ``ratio_score``   consistency of observed cluster intensities with the
  expected proton ratios (a real compound's multiplets scale with nH)
* ``uniqueness``    down-weights peaks that many candidates also claim
* ``confidence``    weighted combination of the above (0-1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..library.model import Compound, Library


def information_content(clusters) -> float:
    """Evidence carried by matched clusters: a singlet counts 1, every extra
    resolved multiplet line adds 0.5 (capped at 3 per cluster). A compound
    identified by one singlet is weak evidence; multiplets and several
    clusters are strong evidence."""
    return float(sum(min(1.0 + 0.5 * (len(cl.lines) - 1), 3.0) for cl in clusters))


def _cluster_match(cl, field, peaks_ppm, peaks_h, tol_scale, line_tol):
    """Best shift for a cluster; returns (found, shift, matched_fraction, height, peak_idx)."""
    lines = np.array(cl.lines, float)
    pos = cl.ppm + lines[:, 0] / field
    w = lines[:, 1]
    tol = cl.tol * tol_scale
    lo, hi = pos.min() - tol - line_tol, pos.max() + tol + line_tol
    cand = np.where((peaks_ppm >= lo) & (peaks_ppm <= hi))[0]
    if cand.size == 0:
        return False, 0.0, 0.0, 0.0, []
    # candidate shifts: align each line with each candidate peak
    shifts = {0.0}
    for p in peaks_ppm[cand]:
        for q in pos:
            d = p - q
            if abs(d) <= tol:
                shifts.add(round(d, 5))
    best = (0.0, 0.0, [], 0.0)
    for sh in shifts:
        frac, used = 0.0, []
        for q, wi in zip(pos + sh, w):
            d = np.abs(peaks_ppm[cand] - q)
            k = int(np.argmin(d))
            if d[k] <= line_tol:
                frac += wi
                used.append(int(cand[k]))
        # prefer high fraction, then small shift
        score = frac - 0.1 * abs(sh) / max(tol, 1e-9)
        if score > best[3]:
            best = (frac, sh, used, score)
    frac, sh, used, _ = best
    h = float(np.sum(peaks_h[list(set(used))])) if used else 0.0
    return frac > 0, sh, frac, h, sorted(set(used))


def match_peaks(peaks: pd.DataFrame, library: Library, field_mhz: float = 600.0,
                tol_scale: float = 1.0, line_tol: float = 0.004, min_line_fraction: float = 0.5,
                min_clusters: int = 1, min_coverage: float = 0.5,
                ppm_range: tuple[float, float] = (0.5, 9.5),
                exclude: list[tuple[float, float]] | None = ((4.65, 4.95),),
                weights: dict | None = None, info_base: float = 0.7) -> pd.DataFrame:
    """Score every library compound against an experimental peak list.

    ``peaks`` needs columns ``ppm`` and ``height`` (from :func:`pick_peaks`).
    Clusters outside ``ppm_range`` or inside ``exclude`` are not counted
    (they could not be observed). ``info_base`` sets how strongly compounds
    with little spectral information (a single singlet) are down-weighted:
    confidence x (1 - info_base ** information); lower = milder penalty.
    """
    # defaults tuned on standard mixtures (benchmarks/tune_match.py, leave-one-out)
    w = {"coverage": 0.40, "shift": 0.10, "ratio": 0.20, "unique": 0.0}
    w.update(weights or {})
    wsum = sum(w.values()) or 1.0
    pp = peaks["ppm"].to_numpy(float)
    ph = peaks["height"].to_numpy(float) if "height" in peaks else np.ones(pp.size)
    rows, claims = [], {}
    per_comp = []
    for comp in library:
        vis = []
        for i, cl in enumerate(comp.visible_clusters(ppm_range=ppm_range)):
            if exclude and any(min(a, b) <= cl.ppm <= max(a, b) for a, b in exclude):
                continue
            vis.append(cl)
        if not vis:
            continue
        res = [_cluster_match(cl, field_mhz, pp, ph, tol_scale, line_tol) for cl in vis]
        found = [r[2] >= min_line_fraction for r in res]
        n_found = int(sum(found))
        if n_found < min_clusters:
            continue
        nh_tot = sum(cl.nH for cl in vis)
        nh_found = sum(cl.nH for cl, f in zip(vis, found) if f)
        coverage = nh_found / nh_tot if nh_tot else 0.0
        if coverage < min_coverage:
            continue
        shifts = [r[1] / (cl.tol * tol_scale) for cl, r, f in zip(vis, res, found) if f]
        shift_score = float(np.mean(np.exp(-0.5 * (np.array(shifts) / 0.5) ** 2))) if shifts else 0.0
        per_proton = [r[3] / (cl.nH * max(r[2], 1e-3)) for cl, r, f in zip(vis, res, found) if f and r[3] > 0]
        if len(per_proton) >= 2:
            pr = np.log(np.array(per_proton))
            ratio_score = float(np.exp(-np.std(pr)))
        else:
            ratio_score = 0.5
        used = sorted({i for r, f in zip(res, found) if f for i in r[4]})
        for i in used:
            claims[i] = claims.get(i, 0) + 1
        per_comp.append((comp, vis, res, found, coverage, shift_score, ratio_score, used, nh_tot))
    for comp, vis, res, found, coverage, shift_score, ratio_score, used, nh_tot in per_comp:
        uniq = float(np.mean([1.0 / claims[i] for i in used])) if used else 0.0
        conf = (w["coverage"] * coverage + w["shift"] * shift_score + w["ratio"] * ratio_score
                + w["unique"] * uniq) / wsum
        info = information_content([cl for cl, f in zip(vis, found) if f])
        conf *= 1.0 - info_base ** info
        rows.append({
            "compound_id": comp.id, "compound": comp.name, "ecoli": comp.ecoli,
            "n_clusters": len(vis), "n_matched": int(sum(found)), "coverage": round(coverage, 4),
            "shift_score": round(shift_score, 4), "ratio_score": round(ratio_score, 4),
            "uniqueness": round(uniq, 4), "information": round(info, 2),
            "confidence": round(conf, 4),
            "matched_ppm": ";".join(f"{cl.ppm + r[1]:.3f}" for cl, r, f in zip(vis, res, found) if f),
            "missing_ppm": ";".join(f"{cl.ppm:.3f}" for cl, f in zip(vis, found) if not f),
            "group_key": comp.group_key,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["confidence", "coverage"], ascending=False)
    # one row per chemical identity (BMRB has duplicate entries)
    df = df.drop_duplicates("group_key").drop(columns="group_key").reset_index(drop=True)
    return df
