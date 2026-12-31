"""Build library entries from your own standards and import external tables.

* :func:`compound_from_spectrum` -- an authentic standard measured on *your*
  spectrometer becomes a library compound (tag ``in-house``), giving MSI
  level-1 identifications and exact multiplet patterns at your field / pH.
* :func:`import_peak_table` -- CSV with ``compound_name, ppm[, nH, multiplicity,
  compound_id, c_ppm]`` (e.g. exported from HMDB, Chenomx or your own notes).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.peaks import pick_peaks
from ..core.spectrum import Spectrum1D
from .model import Cluster, Compound, Library, binomial_lines, multiplet_from_lines

_MULT_N = {"s": 0, "d": 1, "t": 2, "q": 3, "p": 4, "quint": 4, "sext": 5, "sept": 6}


def compound_from_spectrum(s: Spectrum1D, name: str, regions: list[tuple], compound_id: str | None = None,
                           threshold_snr: float = 10.0, tol: float = 0.03, **ids) -> Compound:
    """``regions``: list of ``(lo_ppm, hi_ppm, nH)`` -- one per multiplet of the
    standard. Lines are picked inside each region; their relative intensities
    and Hz offsets define the cluster's multiplet."""
    clusters = []
    for reg in regions:
        lo, hi, nh = float(reg[0]), float(reg[1]), float(reg[2])
        pk = pick_peaks(s, threshold=threshold_snr, region=(lo, hi), prominence_snr=2)
        if pk.empty:
            raise ValueError(f"no peaks found in {lo}-{hi} ppm for {name}")
        h = pk["height"].clip(lower=0).to_numpy(float)
        centre = float(np.average(pk["ppm"], weights=h))
        lines = [[round((p - centre) * s.sf, 3), round(float(x / h.sum()), 4)]
                 for p, x in zip(pk["ppm"], h)]
        clusters.append(Cluster(ppm=round(centre, 4), nH=nh, lines=lines,
                                mult=multiplet_from_lines(lines), tol=tol))
    return Compound(id=compound_id or f"inhouse:{name}", name=name, clusters=clusters,
                    field_mhz=s.sf, source="in-house standard", tags=["in-house", "standard"],
                    **{k: v for k, v in ids.items() if k in ("kegg", "hmdb", "pubchem", "chebi",
                                                              "formula", "inchi")})


def compound_from_pure_spectrum(s: Spectrum1D, name: str, n_protons: float | None = None,
                                compound_id: str | None = None, source: str = "pure spectrum", min_height: float = 0.02,
                                gap_hz: float = 17.0, exclude=((4.6, 5.0), (-0.5, 0.2)), max_lines: int = 40,
                                tol: float = 0.03, tags=(), **ids) -> Compound:
    """Library compound from a whole spectrum of one pure compound, without manual regions.

    Lines above ``min_height`` of the highest line are grouped into multiplets (a gap of more
    than ``gap_hz`` separates them); proton numbers come from the integrals, scaled to
    ``n_protons``. ``exclude``: water and the reference signal."""
    from scipy.signal import find_peaks
    ppm, y = np.asarray(s.ppm, float), np.asarray(np.real(s.data), float)
    if ppm[0] > ppm[-1]:
        ppm, y = ppm[::-1], y[::-1]
    y = np.clip(y, 0, None)
    for lo, hi in exclude:
        y[(ppm >= lo) & (ppm <= hi)] = 0
    top = float(y.max())
    if top <= 0:
        raise ValueError(f"no signals in the spectrum of {name}")
    pk, _ = find_peaks(y, height=min_height * top, prominence=0.4 * min_height * top)
    if not pk.size:
        raise ValueError(f"no peaks found for {name}")
    step = float(np.median(np.diff(ppm)))
    clusters = []
    for idx in np.split(pk, np.flatnonzero(np.diff(ppm[pk]) * s.sf > gap_hz) + 1):
        idx = np.sort(idx[np.argsort(-y[idx])[:max_lines]])
        pad = int(round(gap_hz / 2 / s.sf / step))
        area = float(y[max(0, idx[0] - pad): idx[-1] + pad + 1].sum())
        h = y[idx]
        centre = float(np.average(ppm[idx], weights=h))
        lines = [[round((p - centre) * s.sf, 3), round(float(x / h.sum()), 4)] for p, x in zip(ppm[idx], h)]
        clusters.append([area, Cluster(ppm=round(centre, 4), nH=1.0, lines=lines, mult=multiplet_from_lines(lines), tol=tol)])
    total = sum(a for a, _ in clusters)
    clusters = [c for c in clusters if c[0] >= 0.01 * total]
    n = float(n_protons or len(clusters))
    for a, c in clusters:
        c.nH = round(a / total * n, 2)
    return Compound(id=compound_id or f"pure:{name}", name=name, clusters=[c for _, c in clusters][::-1], field_mhz=s.sf,
                    source=source, tags=list(tags), **{k: v for k, v in ids.items() if k in Compound.__dataclass_fields__})


def import_peak_table(path_or_df, source: str = "user", default_j_hz: float = 7.0,
                      default_tol: float = 0.03) -> Library:
    df = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df.copy()
    cols = {c.lower(): c for c in df.columns}
    name_c = cols.get("compound_name") or cols.get("name") or cols.get("compound")
    ppm_c = cols.get("ppm") or cols.get("shift_ppm") or cols.get("shift")
    if not name_c or not ppm_c:
        raise ValueError("table needs compound_name and ppm columns")
    id_c = cols.get("compound_id") or cols.get("id")
    comps = []
    for key, g in df.groupby(id_c or name_c, sort=False):
        name = str(g[name_c].iloc[0])
        clusters = []
        for _, r in g.iterrows():
            nh = float(r[cols["nh"]]) if "nh" in cols and pd.notna(r[cols["nh"]]) else 1.0
            mult = str(r[cols["multiplicity"]]).lower() if "multiplicity" in cols and pd.notna(
                r[cols["multiplicity"]]) else "s"
            lines = binomial_lines(_MULT_N.get(mult, 0), default_j_hz)
            c_ppm = float(r[cols["c_ppm"]]) if "c_ppm" in cols and pd.notna(r[cols["c_ppm"]]) else None
            clusters.append(Cluster(ppm=float(r[ppm_c]), nH=nh, lines=lines, mult=mult,
                                    c_ppm=c_ppm, tol=default_tol))
        comps.append(Compound(id=str(key), name=name, clusters=clusters, source=source,
                              tags=[source]))
    return Library(comps, {"source": source})
