"""2D identification: HSQC / HMBC-free C-H matching and TOCSY / COSY spin
system matching (COLMAR-style query of a 2D peak list against the library).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..library.model import Library


def estimate_offset_2d(peaks: pd.DataFrame, library: Library, h_range: float = 0.15,
                       c_range: float = 5.0, h_bin: float = 0.004, c_bin: float = 0.08,
                       c_window: tuple[float, float] = (5.0, 160.0)) -> tuple[float, float, float]:
    """Global (dH, dC) offset that best overlays a 2D peak list on the
    library's HSQC pairs, by FFT cross-correlation of blurred peak maps.
    Returns (dH, dC, score) - add the offsets to the experimental axes."""
    from scipy import ndimage as ndi
    pts = np.array([(h, c) for comp in library for h, c, *_ in comp.hsqc_peaks()
                    if c is not None and c_window[0] <= c <= c_window[1] and 0 <= h <= 10])
    if peaks.empty or not len(pts):
        return 0.0, 0.0, 0.0
    H0, H1, C0, C1 = -0.5, 10.5, c_window[0] - c_range - 1, c_window[1] + c_range + 1
    nh, nc = int((H1 - H0) / h_bin), int((C1 - C0) / c_bin)

    def raster(h, c, w=None):
        img = np.zeros((nh, nc))
        i = ((np.asarray(h) - H0) / h_bin).astype(int)
        j = ((np.asarray(c) - C0) / c_bin).astype(int)
        ok = (i >= 0) & (i < nh) & (j >= 0) & (j < nc)
        np.add.at(img, (i[ok], j[ok]), 1.0 if w is None else np.asarray(w)[ok])
        return ndi.gaussian_filter(img, (0.012 / h_bin, 0.3 / c_bin))

    w = np.log1p(peaks["snr"].clip(lower=1).to_numpy(float)) if "snr" in peaks else None
    A = raster(peaks["f2_ppm"], peaks["f1_ppm"], w)
    B = raster(pts[:, 0], pts[:, 1])
    cc = np.fft.irfft2(np.fft.rfft2(B) * np.conj(np.fft.rfft2(A)), A.shape)
    mh, mc = int(h_range / h_bin), int(c_range / c_bin)
    di = np.r_[0:mh + 1, nh - mh:nh]
    dj = np.r_[0:mc + 1, nc - mc:nc]
    sub = cc[np.ix_(di, dj)]
    a, b = np.unravel_index(np.argmax(sub), sub.shape)
    si, sj = di[a], dj[b]
    si = si - nh if si > nh // 2 else si
    sj = sj - nc if sj > nc // 2 else sj
    return float(si * h_bin), float(sj * c_bin), float(sub.max())


def match_hsqc(peaks: pd.DataFrame, library: Library, tol_h: float = 0.03, tol_c: float = 0.5,
               min_matched: int = 1, min_fraction: float = 0.5, edited: bool = False,
               c_range: tuple[float, float] = (5.0, 165.0), auto_reference: bool = False) -> pd.DataFrame:
    """Match HSQC peaks (columns ``f2_ppm`` = 1H, ``f1_ppm`` = 13C, optional
    ``sign``) to library C-H pairs.

    ``auto_reference=True`` first finds the global 1H/13C offset that best
    overlays the peaks on the library (uncalibrated indirect dimension).
    ``edited=True`` additionally requires CH2 peaks to be negative and CH/CH3
    positive (multiplicity-edited HSQC, e.g. Bruker hsqcedetgpsisp).
    """
    if peaks.empty:
        return pd.DataFrame()
    H = peaks["f2_ppm"].to_numpy(float)
    C = peaks["f1_ppm"].to_numpy(float)
    dh = dc = 0.0
    if auto_reference:
        dh, dc, _ = estimate_offset_2d(peaks, library)
        H, C = H + dh, C + dc
    S = peaks["sign"].to_numpy(int) if "sign" in peaks else np.ones(H.size, int)
    rows, claims, per = [], {}, []
    for comp in library:
        hs = [h for h in comp.hsqc_peaks() if c_range[0] <= h[1] <= c_range[1]]
        if not hs:
            continue
        matched, used, errs = 0, [], []
        for h_ppm, c_ppm, nh, ch, k in hs:
            th = max(tol_h, comp.clusters[k].tol) if k >= 0 else tol_h
            d = ((H - h_ppm) / th) ** 2 + ((C - c_ppm) / tol_c) ** 2
            if edited and ch:
                want = -1 if ch == "CH2" else 1
                d = np.where(S == want, d, np.inf)
            j = int(np.argmin(d))
            if d[j] <= 1.0:
                matched += 1
                used.append(j)
                errs.append(np.sqrt(d[j]))
        frac = matched / len(hs)
        if matched < min_matched or frac < min_fraction:
            continue
        for j in set(used):
            claims[j] = claims.get(j, 0) + 1
        per.append((comp, hs, matched, frac, used, errs))
    for comp, hs, matched, frac, used, errs in per:
        uniq = float(np.mean([1.0 / claims[j] for j in set(used)])) if used else 0.0
        err_score = float(np.mean(np.exp(-np.array(errs) ** 2))) if errs else 0.0
        conf = (0.5 * frac + 0.3 * err_score + 0.2 * uniq) * (1 - 0.5 ** matched)
        rows.append({"compound_id": comp.id, "compound": comp.name, "ecoli": comp.ecoli,
                     "n_ch": len(hs), "n_matched": matched, "fraction": round(frac, 3),
                     "error_score": round(err_score, 3), "uniqueness": round(uniq, 3),
                     "confidence": round(conf, 4), "group_key": comp.group_key})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("confidence", ascending=False).drop_duplicates("group_key")
    df = df.drop(columns="group_key").reset_index(drop=True)
    df.attrs["offset_h"], df.attrs["offset_c"] = dh, dc
    return df


def match_tocsy(peaks: pd.DataFrame, library: Library, tol: float = 0.03, kind: str = "tocsy",
                min_fraction: float = 0.5, diagonal_tol: float = 0.05) -> pd.DataFrame:
    """Match homonuclear cross peaks (``f2_ppm``, ``f1_ppm``) to library
    TOCSY (spin-system) or COSY (2/3-bond) cluster pairs. Diagonal peaks are
    ignored; a pair is found if either symmetric cross peak is present."""
    if peaks.empty:
        return pd.DataFrame()
    p = peaks[np.abs(peaks["f2_ppm"] - peaks["f1_ppm"]) > diagonal_tol]
    X, Y = p["f2_ppm"].to_numpy(float), p["f1_ppm"].to_numpy(float)
    rows = []
    for comp in library:
        pairs = comp.tocsy if kind == "tocsy" else comp.cosy
        pairs = [(i, j) for i, j in pairs
                 if abs(comp.clusters[i].ppm - comp.clusters[j].ppm) > diagonal_tol]
        if not pairs:
            continue
        found = 0
        for i, j in pairs:
            a, b = comp.clusters[i].ppm, comp.clusters[j].ppm
            ta, tb = max(tol, comp.clusters[i].tol), max(tol, comp.clusters[j].tol)
            hit = (((np.abs(X - a) <= ta) & (np.abs(Y - b) <= tb)) |
                   ((np.abs(X - b) <= tb) & (np.abs(Y - a) <= ta))).any()
            found += bool(hit)
        frac = found / len(pairs)
        if frac >= min_fraction and found:
            rows.append({"compound_id": comp.id, "compound": comp.name, "ecoli": comp.ecoli,
                         "n_pairs": len(pairs), "n_found": found, "fraction": round(frac, 3),
                         "confidence": round(frac * (1 - 0.5 ** found), 4),
                         "group_key": comp.group_key})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("confidence", ascending=False).drop_duplicates("group_key")
    return df.drop(columns="group_key").reset_index(drop=True)


def library_hsqc_overlay(library: Library, compound_ids: list[str]) -> pd.DataFrame:
    rows = []
    for cid in compound_ids:
        c = library[cid]
        for h, cc, nh, ch, k in c.hsqc_peaks():
            rows.append({"compound": c.name, "h_ppm": h, "c_ppm": cc, "nH": nh, "type": ch})
    return pd.DataFrame(rows)
