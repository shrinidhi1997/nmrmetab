"""GC-MS batch analysis: detect + identify peaks in every run, align them
across samples and build a compounds x samples area table (optionally
normalised to an internal standard such as ribitol, or to the total area)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import Chromatogram, read_gcms
from .match import LibraryIndex, MatchConfig, identify_peaks
from .processing import GCMSConfig, assign_ri, detect_peaks


@dataclass
class GCMSResult:
    chromatograms: dict = field(default_factory=dict)    # sample -> Chromatogram
    peaks: dict = field(default_factory=dict)            # sample -> list[GCPeak]
    identifications: dict = field(default_factory=dict)  # sample -> DataFrame
    table: pd.DataFrame | None = None                    # samples x compounds (areas)
    aligned: pd.DataFrame | None = None                  # feature annotations
    notes: list = field(default_factory=list)


def analyse_one(src, index: LibraryIndex | None, gcfg: GCMSConfig | None = None,
                mcfg: MatchConfig | None = None, alkanes=None, ri_system="kovats", sample_id=None):
    c = src if isinstance(src, Chromatogram) else read_gcms(src, sample_id=sample_id)
    peaks = detect_peaks(c, gcfg or GCMSConfig())
    assign_ri(peaks, alkanes)
    ident = identify_peaks(peaks, index, mcfg, ri_system=ri_system) if index is not None and len(index) else \
        pd.DataFrame([p.as_dict() for p in peaks]).assign(name="unknown", confidence=0.0)
    return c, peaks, ident


def _dot(a_mz, a_i, b_mz, b_i):
    va, vb = np.zeros(1001), np.zeros(1001)
    for v, m, i in ((va, a_mz, a_i), (vb, b_mz, b_i)):
        k = np.clip(np.round(m).astype(int), 0, 1000)
        np.maximum.at(v, k, np.sqrt(np.asarray(i, float)))
    n = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(va @ vb / n) if n else 0.0


def align_samples(peaks: dict, idents: dict, rt_tol_s: float = 3.0, min_confidence: float = 0.5,
                  min_similarity: float = 0.85, use_ri: bool = True, ri_tol: float = 10.0) -> tuple:
    """Group peaks across samples into features.

    Identified peaks (confidence >= ``min_confidence``) are merged by name within
    3 x ``rt_tol_s``; the others by retention time (or RI) and spectral
    similarity. Returns (areas samples x features, feature annotation table)."""
    feats = []   # dict(name, rt, ri, mz, it, members{sample: area}, conf)
    for sid, plist in peaks.items():
        idf = idents.get(sid)
        for k, p in enumerate(plist):
            row = idf.iloc[k] if idf is not None and k < len(idf) else None
            conf = float(row["confidence"]) if row is not None and pd.notna(row.get("confidence")) else 0.0
            name = str(row["name"]) if row is not None and conf >= min_confidence else None
            best, bestd = None, np.inf
            for f in feats:
                if name and f["name"] == name:
                    d = abs(f["rt"] - p.rt)
                    if d <= 3 * rt_tol_s and d < bestd:
                        best, bestd = f, d
                elif not name and not f["named"]:
                    if use_ri and p.ri is not None and f["ri"] is not None:
                        d = abs(f["ri"] - p.ri)
                        ok = d <= ri_tol
                    else:
                        d = abs(f["rt"] - p.rt)
                        ok = d <= rt_tol_s
                    if ok and d < bestd and _dot(p.mz, p.intensity, f["mz"], f["it"]) >= min_similarity:
                        best, bestd = f, d
            if best is not None and sid in best["members"]:
                if best["named"]:
                    best["members"][sid] += p.area   # split peak of the same compound
                    continue
                best = None
            if best is None:
                feats.append({"name": name, "named": bool(name), "rt": p.rt, "ri": p.ri, "mz": p.mz,
                              "it": p.intensity, "members": {sid: p.area}, "conf": [conf],
                              "model_ion": p.model_ion})
            else:
                n = len(best["members"])
                best["rt"] = (best["rt"] * n + p.rt) / (n + 1)
                if p.ri is not None and best["ri"] is not None:
                    best["ri"] = (best["ri"] * n + p.ri) / (n + 1)
                best["members"][sid] = p.area
                best["conf"].append(conf)
    rows, cols = [], {}
    for f in sorted(feats, key=lambda f: f["rt"]):
        label = f["name"] or f"unknown RT {f['rt'] / 60:.2f}"
        base, i = label, 2
        while label in cols:
            label = f"{base} #{i}"
            i += 1
        cols[label] = f["members"]
        rows.append({"feature": label, "rt_min": round(f["rt"] / 60, 3),
                     "ri": None if f["ri"] is None else round(f["ri"], 1), "identified": f["named"],
                     "mean_confidence": round(float(np.mean(f["conf"])), 3), "n_samples": len(f["members"]),
                     "model_ion": f["model_ion"],
                     "top_ions": " ".join(str(int(round(m))) for m in f["mz"][np.argsort(-f["it"])[:5]])})
    table = pd.DataFrame(cols).reindex(list(peaks)).fillna(0.0)
    return table, pd.DataFrame(rows)


def normalise_areas(table: pd.DataFrame, method: str = "none", internal_standard: str | None = None):
    """none | total (each sample sums to 1) | internal standard (divide by its area)."""
    if method == "total":
        return table.div(table.sum(axis=1).replace(0, np.nan), axis=0)
    if method == "internal_standard" and internal_standard:
        cols = [c for c in table.columns if internal_standard.lower() in c.lower()]
        if not cols:
            raise ValueError(f"internal standard '{internal_standard}' not found among the features")
        ref = table[cols[0]].replace(0, np.nan)
        return table.drop(columns=[cols[0]]).div(ref, axis=0)
    return table


def analyse(paths, library=None, gcfg: GCMSConfig | None = None, mcfg: MatchConfig | None = None,
            alkanes=None, ri_system="kovats", sample_ids=None, identified_only: bool = False,
            normalisation: str = "none", internal_standard: str | None = None, progress=None,
            index: LibraryIndex | None = None) -> GCMSResult:
    mcfg = mcfg or MatchConfig()
    if index is None and library is not None and len(library):
        index = LibraryIndex(library, mcfg)
    res = GCMSResult()
    for i, src in enumerate(paths):
        sid = sample_ids[i] if sample_ids else None
        if progress:
            progress(i, len(paths), str(getattr(src, "sample_id", src)))
        c, peaks, ident = analyse_one(src, index, gcfg, mcfg, alkanes, ri_system, sid)
        res.chromatograms[c.sample_id] = c
        res.peaks[c.sample_id] = peaks
        res.identifications[c.sample_id] = ident
    if res.peaks:
        table, ann = align_samples(res.peaks, res.identifications)
        if identified_only:
            keep = ann.loc[ann["identified"], "feature"]
            table, ann = table[keep], ann[ann["identified"]]
        try:
            table = normalise_areas(table, normalisation, internal_standard)
        except ValueError as exc:
            res.notes.append(str(exc))
        res.table, res.aligned = table, ann
    if progress:
        progress(len(paths), len(paths), "done")
    return res


# --------------------------------------------------------------------- simulation (tests / demos)
def simulate_run(entries, rts_s, amounts, run_s: float = 900.0, scan_hz: float = 5.0, width_s: float = 1.2,
                 noise: float = 30.0, baseline: float = 500.0, mz_range=(40, 600), seed: int = 0,
                 sample_id="sim") -> Chromatogram:
    """Synthetic EI chromatogram: Gaussian elution profiles of library spectra."""
    rng = np.random.default_rng(seed)
    rt = np.arange(0, run_s, 1 / scan_hz)
    masses = np.arange(mz_range[0], mz_range[1] + 1)
    M = np.zeros((rt.size, masses.size))
    for e, t0, a in zip(entries, rts_s, amounts):
        prof = np.exp(-0.5 * ((rt - t0) / (width_s / 2.355)) ** 2)
        spec = np.zeros(masses.size)
        k = np.round(e.mz).astype(int) - mz_range[0]
        ok = (k >= 0) & (k < masses.size)
        spec[k[ok]] = e.intensity[ok] / e.intensity.max()
        M += a * prof[:, None] * spec[None, :]
    M += baseline * (1 + 0.5 * rt / run_s)[:, None] / masses.size * 20
    M += np.abs(rng.normal(0, noise, M.shape))
    mzs, its = [], []
    for row in M:
        keep = row > 3 * noise
        mzs.append(masses[keep].astype(float))
        its.append(row[keep])
    return Chromatogram(rt, mzs, its, sample_id=sample_id, params={"format": "simulated"})
