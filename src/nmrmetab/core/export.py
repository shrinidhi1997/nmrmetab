"""Export spectra, datasets and tables (CSV, Excel, JCAMP-DX, NPZ, MetaboAnalyst)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import Dataset
from .spectrum import Spectrum1D, Spectrum2D


def spectrum_to_csv(s: Spectrum1D, path) -> Path:
    path = Path(path)
    pd.DataFrame({"ppm": s.ppm, "intensity": np.real(s.data)}).to_csv(path, index=False)
    return path


def spectrum_to_jcamp(s: Spectrum1D, path, title: str | None = None) -> Path:
    """Write a JCAMP-DX 5.01 file with (X++(Y..Y)) XYDATA in ppm (AFFN)."""
    path = Path(path)
    y = np.real(s.data).astype(float)
    ppm = s.ppm
    yfactor = max(np.max(np.abs(y)), 1e-30) / 1e9
    yi = np.round(y / yfactor).astype(np.int64)
    lines = [
        f"##TITLE={title or s.sample_id}",
        "##JCAMP-DX=5.01",
        "##DATA TYPE=NMR SPECTRUM",
        "##DATA CLASS=XYDATA",
        "##ORIGIN=nmrmetab",
        "##OWNER=",
        f"##.OBSERVE FREQUENCY={s.sf}",
        f"##.OBSERVE NUCLEUS=^{s.params.get('nucleus', '1H')}",
        "##XUNITS=PPM",
        "##YUNITS=ARBITRARY UNITS",
        "##XFACTOR=1.0",
        f"##YFACTOR={yfactor:.10g}",
        f"##FIRSTX={ppm[0]:.8f}",
        f"##LASTX={ppm[-1]:.8f}",
        f"##NPOINTS={len(y)}",
        f"##FIRSTY={yi[0] * yfactor:.10g}",
        "##XYDATA=(X++(Y..Y))",
    ]
    step = 8
    for i in range(0, len(yi), step):
        lines.append(f"{ppm[i]:.8f} " + " ".join(str(v) for v in yi[i:i + step]))
    lines.append("##END=")
    path.write_text("\n".join(lines))
    return path


def spectrum_to_npz(s: Spectrum1D | Spectrum2D, path) -> Path:
    path = Path(path)
    if isinstance(s, Spectrum1D):
        np.savez_compressed(path, data=s.data, ppm=s.ppm if s.ppm is not None else np.array([]),
                            params=json.dumps(s.params, default=str),
                            history=json.dumps(s.history, default=str), domain=s.domain)
    else:
        np.savez_compressed(path, data=s.data, ppm_f1=s.ppm_f1, ppm_f2=s.ppm_f2,
                            params=json.dumps(s.params, default=str),
                            history=json.dumps(s.history, default=str), domain=s.domain)
    return path


def load_npz(path) -> Spectrum1D | Spectrum2D:
    z = np.load(path, allow_pickle=False)
    params = json.loads(str(z["params"]))
    hist = [tuple(h) for h in json.loads(str(z["history"]))]
    if "ppm_f1" in z:
        return Spectrum2D(z["data"], params, str(z["domain"]), z["ppm_f1"], z["ppm_f2"], hist)
    ppm = z["ppm"] if z["ppm"].size else None
    return Spectrum1D(z["data"], params, str(z["domain"]), ppm, hist)


def table_to_file(df: pd.DataFrame, path, index: bool = True) -> Path:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df.to_excel(path, index=index)
    elif path.suffix.lower() in (".tsv", ".txt"):
        df.to_csv(path, sep="\t", index=index)
    else:
        df.to_csv(path, index=index)
    return path


def dataset_to_csv(ds: Dataset, path, include_meta: bool = True) -> Path:
    df = ds.to_frame()
    if include_meta and len(ds.meta.columns):
        df = pd.concat([ds.meta, df], axis=1)
    return table_to_file(df, path)


def to_metaboanalyst(table: pd.DataFrame, groups: pd.Series, path) -> Path:
    """MetaboAnalyst 'samples in rows (unpaired)' CSV: Sample, Label, features..."""
    out = table.copy()
    out.insert(0, "Label", groups.reindex(out.index).values)
    out.index.name = "Sample"
    return table_to_file(out, path)


def write_report_json(obj: dict, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path
