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
