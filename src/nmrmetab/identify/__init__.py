"""Compound identification.

* :func:`match_peaks`       classic peak-list matching (coverage, shift, ratios, uniqueness)
* :func:`profile`           Chenomx/ASICS-style targeted profiling with concentrations
* :func:`match_hsqc`        2D HSQC C-H matching; :func:`match_tocsy` spin systems
* :func:`stocsy_identify`   STOCSY-assisted identification across samples
* :func:`estimate_offset`   library-based referencing when no internal standard
* :func:`fuse`              evidence fusion -> confidence + MSI level
* :func:`identify`          one-call convenience wrapper
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .consensus import fuse  # noqa: F401
from .peak_matching import information_content, match_peaks  # noqa: F401
from .profiling import ProfilingResult, profile, select_candidates  # noqa: F401
from .shape import shape_scores  # noqa: F401
from .stocsy import correlated_peaks, stocsy, stocsy_identify  # noqa: F401
from .twod import match_hsqc, match_tocsy  # noqa: F401


def estimate_offset(peaks: pd.DataFrame, library, field_mhz: float = 600.0,
                    max_offset: float = 0.3, step: float = 0.002,
                    common: list[str] | None = None) -> float:
    """Global chemical-shift offset (ppm) that best aligns a peak list with the
    library of common metabolites -- referencing without DSS/TSP.

    Returns the offset to *add* to the experimental axis.
    """
    from ..library.model import Library

    lib = library if common is None else Library(
        [c for n in common for c in library.search(n)[:1]])
    if common is None:
        lib = library.filter(ecoli_only=True, dedupe=True)
    centres = np.array([cl.ppm for c in lib for cl in c.visible_clusters(ppm_range=(0.5, 9.5))])
    weights = np.array([cl.nH for c in lib for cl in c.visible_clusters(ppm_range=(0.5, 9.5))])
    pp = peaks["ppm"].to_numpy(float)
    h = np.log1p(peaks["height"].clip(lower=0).to_numpy(float)) if "height" in peaks else np.ones(pp.size)
    best, best_off = -1.0, 0.0
    for off in np.arange(-max_offset, max_offset + step / 2, step):
        d = np.abs((pp + off)[:, None] - centres[None, :])
        score = float(np.sum(h[:, None] * weights[None, :] * np.exp(-0.5 * (d / 0.004) ** 2)))
        if score > best:
            best, best_off = score, float(off)
    return best_off


def identify(spectrum, library=None, methods=("match", "shape", "profile"), peaks=None,
             candidates_top: int = 150, ecoli_only: bool = False, reference: dict | None = None,
             hsqc_peaks: pd.DataFrame | None = None, tocsy_peaks: pd.DataFrame | None = None,
             match_kw: dict | None = None, profile_kw: dict | None = None,
             in_house_ids: set | None = None, prefiltered: bool = False,
             shape_kw: dict | None = None, fusion_weights: dict | None = None) -> dict:
    """Run the requested identification methods on one processed spectrum and
    fuse their evidence. Returns a dict of tables (and the profiling result)."""
    from ..core.peaks import pick_peaks
    from ..library.model import load_default_library

    lib = library or load_default_library()
    if not prefiltered:
        lib = lib.filter(ecoli_only=ecoli_only, dedupe=True)
    if peaks is None:
        peaks = pick_peaks(spectrum, threshold=8, exclude=[(4.4, 5.2), (-0.3, 0.3)])
    out: dict = {"peaks": peaks}
    mm = match_peaks(peaks, lib, spectrum.sf, **(match_kw or {}))
    if "match" in methods:
        out["match"] = mm
    if "shape" in methods:
        out["shape"] = shape_scores(spectrum, lib, **(shape_kw or {}))
    if "profile" in methods:
        from ..library.model import Library
        ids = list(mm["compound_id"].head(candidates_top)) if not mm.empty else []
        cand = Library([lib[i] for i in ids])
        prior = dict(zip(mm["compound_id"], mm["confidence"])) if not mm.empty else None
        res = profile(spectrum, cand, reference=reference, prior=prior, **(profile_kw or {}))
        out["profile"] = res.table
        out["profile_result"] = res
    if hsqc_peaks is not None:
        out["hsqc"] = match_hsqc(hsqc_peaks, lib)
    if tocsy_peaks is not None:
        out["tocsy"] = match_tocsy(tocsy_peaks, lib)
    out["consensus"] = fuse({k: v for k, v in out.items()
                             if k in ("match", "shape", "profile", "hsqc", "tocsy")},
                            weights=fusion_weights, in_house_ids=in_house_ids)
    return out
