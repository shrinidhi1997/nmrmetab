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


# metabolites found in most samples, with sharp signals that hardly depend on pH
SCALE_MARKERS = ("L-Alanine", "L-Valine", "L-Lactic acid", "L-Isoleucine", "L-Leucine", "L-Threonine", "Glycine",
                 "Creatine", "Acetic acid", "Succinic acid", "Choline", "Betaine", "L-Methionine", "L-Phenylalanine",
                 "L-Tyrosine", "D-Glucose", "L-Arginine", "L-Lysine", "Formic acid", "Ethanol", "Pyruvic acid", "Uracil",
                 "L-Proline", "L-Tryptophan")


def scale_offset(peaks: pd.DataFrame, library, field_mhz: float = 600.0, max_offset: float = 0.03,
                 step: float = 0.001, width: float = 0.0025) -> tuple[float, float]:
    """Small systematic offset between a spectrum and the library, e.g. TSP instead of DSS as
    reference (TSP resonates 0.017 ppm upfield of DSS, so everything else appears 0.017 too high).

    Returns ``(offset to add to the spectrum axis, evidence)``; the evidence is the gain of the
    best offset over no offset in units of the spread over all offsets (> 3.5 is clear)."""
    clusters = []
    for n in SCALE_MARKERS:
        c = next((c for c in library.search(n) if c.name.lower().split("(")[0].strip() == n.lower() and c.aqueous), None)
        if c is not None:
            clusters += [cl for cl in c.visible_clusters(ppm_range=(0.5, 9.5)) if len(cl.lines) <= 4
                         and not 4.4 < cl.ppm < 5.2]
    pp = np.sort(peaks["ppm"].to_numpy(float))
    if len(clusters) < 10 or pp.size < 10:
        return 0.0, 0.0
    offs = np.arange(-max_offset, max_offset + step / 2, step)
    score = np.zeros(offs.size)
    for cl in clusters:
        x = cl.ppm + np.array([ln[0] for ln in cl.lines]) / field_mhz
        want = x[None, :] - offs[:, None]
        k = np.clip(np.searchsorted(pp, want), 1, pp.size - 1)
        d = np.minimum(np.abs(pp[k] - want), np.abs(pp[k - 1] - want))
        score += np.exp(-0.5 * (d / width) ** 2).prod(axis=1) * min(cl.nH, 3.0) * len(cl.lines) ** 0.5
    i = int(np.argmax(score))
    zero = float(score[np.abs(offs) <= 0.0035].max())          # up to 3 Hz-ish needs no correction
    spread = float(np.median(np.abs(score - np.median(score))) * 1.4826) or 1.0
    return float(round(offs[i], 4)), (float(score[i]) - zero) / spread


def identify(spectrum, library=None, methods=("match", "shape", "profile"), peaks=None,
             candidates_top: int = 150, ecoli_only: bool = False, reference: dict | None = None,
             hsqc_peaks: pd.DataFrame | None = None, tocsy_peaks: pd.DataFrame | None = None,
             match_kw: dict | None = None, profile_kw: dict | None = None,
             in_house_ids: set | None = None, prefiltered: bool = False,
             shape_kw: dict | None = None, fusion_weights: dict | None = None,
             auto_scale: bool = True) -> dict:
    """Run the requested identification methods on one processed spectrum and
    fuse their evidence. Returns a dict of tables (and the profiling result).

    ``auto_scale``: correct a small systematic offset between spectrum and library (see
    :func:`scale_offset`) for the comparison; ``scale_offset`` in the result holds the value and
    the ppm values in the tables are on the library (DSS) scale."""
    from ..core.peaks import pick_peaks
    from ..library.model import load_default_library

    lib = library or load_default_library()
    if not prefiltered:
        lib = lib.filter(ecoli_only=ecoli_only, dedupe=True)
    if peaks is None:
        peaks = pick_peaks(spectrum, threshold=8, exclude=[(4.4, 5.2), (-0.3, 0.3)])
    out: dict = {"peaks": peaks, "scale_offset": 0.0}
    if auto_scale:
        off, evidence = scale_offset(peaks, lib, spectrum.sf)
        if evidence > 3.5:
            out["scale_offset"] = off
            spectrum = spectrum.copy()
            spectrum.ppm = spectrum.ppm + off
            peaks = peaks.assign(ppm=peaks["ppm"] + off)
            if reference:
                reference = {**reference, "ppm": reference["ppm"] + off}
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
