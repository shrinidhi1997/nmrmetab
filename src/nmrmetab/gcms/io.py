"""GC-MS data reading/writing: ANDI/AIA netCDF (.cdf), mzML, mzXML, CSV.

Vendor raw formats (Agilent .D, Thermo .raw, Shimadzu .qgd, Leco .peg) are
proprietary: export them to netCDF/AIA from the instrument software or
convert with ProteoWizard ``msconvert --mzML``.
"""
from __future__ import annotations

import base64
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GCMS_EXTENSIONS = (".cdf", ".nc", ".mzml", ".mzxml", ".csv")


@dataclass
class Chromatogram:
    """Centroided/profile GC-MS run: one mass spectrum per scan."""
    rt: np.ndarray                         # seconds, length n_scans
    mz: list                               # per scan: m/z array
    intensity: list                        # per scan: intensity array
    sample_id: str = "sample"
    params: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    _matrix: tuple | None = None

    @property
    def n_scans(self) -> int:
        return len(self.rt)

    @property
    def rt_min(self) -> np.ndarray:
        return np.asarray(self.rt) / 60.0

    def tic(self) -> np.ndarray:
        return np.array([float(np.sum(i)) for i in self.intensity])

    def nominal_matrix(self, mz_min: int | None = None, mz_max: int | None = None):
        """(masses, M) with M[scan, k] = summed intensity at nominal mass masses[k]
        (unit mass binning, m/z rounded with a -0.3 offset as for EI quadrupoles)."""
        if self._matrix is not None and mz_min is None and mz_max is None:
            return self._matrix
        allmz = np.concatenate([np.asarray(m, float) for m in self.mz if len(m)]) if self.n_scans else np.array([])
        lo = int(mz_min if mz_min is not None else (np.floor(allmz.min() + 0.3) if allmz.size else 1))
        hi = int(mz_max if mz_max is not None else (np.floor(allmz.max() + 0.7) if allmz.size else 2))
        masses = np.arange(lo, hi + 1)
        M = np.zeros((self.n_scans, masses.size))
        for i, (m, y) in enumerate(zip(self.mz, self.intensity)):
            if len(m) == 0:
                continue
            k = np.floor(np.asarray(m, float) + 0.3).astype(int) - lo
            ok = (k >= 0) & (k < masses.size)
            np.add.at(M[i], k[ok], np.asarray(y, float)[ok])
        if mz_min is None and mz_max is None:
            self._matrix = (masses, M)
        return masses, M

    def eic(self, mz: float, tol: float = 0.5) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(y)[np.abs(np.asarray(m) - mz) <= tol])) if len(m) else 0.0
                         for m, y in zip(self.mz, self.intensity)])

    def spectrum_at(self, scan: int):
        return np.asarray(self.mz[scan], float), np.asarray(self.intensity[scan], float)


# --------------------------------------------------------------------- readers
def read_gcms(path, sample_id: str | None = None) -> Chromatogram:
    p = Path(path)
    if p.is_dir():  # e.g. Agilent .D folder: look for an exported CDF/mzML inside
        cands = [f for f in p.rglob("*") if f.suffix.lower() in (".cdf", ".mzml", ".mzxml")]
        if not cands:
            raise ValueError(f"{p.name}: vendor raw folder. Export it as AIA/netCDF (.cdf) from the instrument "
                             "software or convert it with ProteoWizard msconvert to mzML.")
        p = cands[0]
    ext = p.suffix.lower()
    sid = sample_id or (p.parent.stem if p.parent.suffix.lower() == ".d" else p.stem)
    if ext in (".cdf", ".nc"):
        c = read_andi(p)
    elif ext == ".mzml":
        c = read_mzml(p)
    elif ext == ".mzxml":
        c = read_mzxml(p)
    elif ext == ".csv":
        c = read_csv_long(p)
    else:
        raise ValueError(f"unsupported GC-MS format: {p.suffix} (use .cdf, .mzML, .mzXML or .csv)")
    c.sample_id = sid
    c.params.setdefault("path", str(p))
    return c


def read_andi(path) -> Chromatogram:
    """ANDI-MS / AIA netCDF (ASTM E2077), as exported by Agilent, Shimadzu, Thermo, Leco."""
    from scipy.io import netcdf_file
    with netcdf_file(str(path), "r", mmap=False) as f:
        v = f.variables
        rt = np.array(v["scan_acquisition_time"].data, float)
        idx = np.array(v["scan_index"].data, int)
        cnt = np.array(v["point_count"].data, int)
        mz = np.array(v["mass_values"].data, float)
        it = np.array(v["intensity_values"].data, float)
        attrs = {k: (a.decode("latin1", "replace") if isinstance(a, bytes) else a)
                 for k, a in f._attributes.items()}
    mzs = [mz[i:i + n] for i, n in zip(idx, cnt)]
    its = [it[i:i + n] for i, n in zip(idx, cnt)]
    return Chromatogram(rt, mzs, its, params={"format": "andi", **{k: v for k, v in attrs.items()
                                                                   if isinstance(v, (str, int, float))}})


def write_andi(c: Chromatogram, path) -> Path:
    """Minimal ANDI-MS writer (used for exports and tests)."""
    from scipy.io import netcdf_file
    n = c.n_scans
    cnt = np.array([len(m) for m in c.mz], np.int32)
    idx = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32) if n else np.zeros(0, np.int32)
    allmz = np.concatenate([np.asarray(m, float) for m in c.mz]) if n else np.zeros(0)
    allit = np.concatenate([np.asarray(i, float) for i in c.intensity]) if n else np.zeros(0)
    with netcdf_file(str(path), "w") as f:
        f.dataset_completeness = b"C1+C2"
        f.ms_template_revision = b"1.0.1"
        f.experiment_title = str(c.sample_id).encode()
        f.createDimension("scan_number", n)
        f.createDimension("point_number", int(allmz.size))
        for name, data, typ, dim in (("scan_acquisition_time", np.asarray(c.rt, float), "d", ("scan_number",)),
                                     ("scan_index", idx, "i", ("scan_number",)),
                                     ("point_count", cnt, "i", ("scan_number",)),
                                     ("total_intensity", c.tic(), "d", ("scan_number",)),
                                     ("mass_values", allmz, "d", ("point_number",)),
                                     ("intensity_values", allit.astype(np.float32), "f", ("point_number",))):
            var = f.createVariable(name, typ, dim)
            var[:] = data
    return Path(path)


def _decode(text: str, bits: int, compressed: bool, big_endian=False) -> np.ndarray:
    raw = base64.b64decode(text) if text else b""
    if compressed and raw:
        raw = zlib.decompress(raw)
    dt = np.dtype((">" if big_endian else "<") + ("f8" if bits == 64 else "f4"))
    return np.frombuffer(raw, dt).astype(float)


def read_mzml(path) -> Chromatogram:
    """mzML (PSI): MS1 spectra only; scan start time in minutes or seconds."""
    import xml.etree.ElementTree as ET
    rts, mzs, its = [], [], []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if not el.tag.endswith("}spectrum") and el.tag != "spectrum":
            continue
        level, rt = 1, None
        for cv in el.iter():
            if not cv.tag.endswith("cvParam"):
                continue
            acc = cv.get("accession")
            if acc == "MS:1000511":
                level = int(float(cv.get("value", 1)))
            elif acc == "MS:1000016":
                rt = float(cv.get("value"))
                unit = (cv.get("unitName") or cv.get("unitAccession") or "").lower()
                if "min" in unit or unit == "uo:0000031":
                    rt *= 60.0
        arrays = {}
        for bda in el.iter():
            if not bda.tag.endswith("binaryDataArray"):
                continue
            bits, comp, kind = 64, False, None
            for cv in bda:
                if not cv.tag.endswith("cvParam"):
                    continue
                acc = cv.get("accession")
                if acc == "MS:1000521":
                    bits = 32
                elif acc == "MS:1000523":
                    bits = 64
                elif acc == "MS:1000574":
                    comp = True
                elif acc == "MS:1000514":
                    kind = "mz"
                elif acc == "MS:1000515":
                    kind = "int"
            b = next((x for x in bda if x.tag.endswith("binary")), None)
            if kind and b is not None:
                arrays[kind] = _decode((b.text or "").strip(), bits, comp)
        if level == 1 and rt is not None and "mz" in arrays:
            rts.append(rt)
            mzs.append(arrays["mz"])
            its.append(arrays.get("int", np.zeros_like(arrays["mz"])))
        el.clear()
    if not rts:
        raise ValueError(f"no MS1 spectra found in {path}")
    o = np.argsort(rts)
    return Chromatogram(np.asarray(rts)[o], [mzs[i] for i in o], [its[i] for i in o], params={"format": "mzml"})


def read_mzxml(path) -> Chromatogram:
    import xml.etree.ElementTree as ET
    rts, mzs, its = [], [], []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if not (el.tag.endswith("}scan") or el.tag == "scan"):
            continue
        if int(el.get("msLevel", "1")) != 1:
            el.clear()
            continue
        rt_s = el.get("retentionTime", "PT0S")
        m = re.match(r"P?T?([\d.]+)([SM]?)", rt_s.upper())
        rt = float(m.group(1)) * (60 if m.group(2) == "M" else 1) if m else 0.0
        pk = next((x for x in el if x.tag.endswith("peaks")), None)
        if pk is not None and pk.text:
            bits = int(pk.get("precision", "32"))
            comp = (pk.get("compressionType") or "none").lower() == "zlib"
            data = _decode(pk.text.strip(), bits, comp, big_endian=True)
            rts.append(rt); mzs.append(data[0::2]); its.append(data[1::2])
        el.clear()
    if not rts:
        raise ValueError(f"no MS1 scans found in {path}")
    return Chromatogram(np.asarray(rts), mzs, its, params={"format": "mzxml"})


def read_csv_long(path) -> Chromatogram:
    """CSV with columns rt (s, or rt_min), mz, intensity (one row per data point)."""
    import pandas as pd
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "rt_min" in cols:
        df["_rt"] = df[cols["rt_min"]] * 60.0
    else:
        df["_rt"] = df[cols.get("rt", cols.get("retention_time", list(df.columns)[0]))]
    mzc, ic = cols.get("mz", cols.get("m/z")), cols.get("intensity", cols.get("abundance"))
    rts, mzs, its = [], [], []
    for rt, sub in df.groupby("_rt", sort=True):
        rts.append(float(rt)); mzs.append(sub[mzc].to_numpy(float)); its.append(sub[ic].to_numpy(float))
    return Chromatogram(np.asarray(rts), mzs, its, params={"format": "csv"})


def find_gcms_files(root) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    out = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".cdf", ".mzml", ".mzxml")]
    return sorted(out)

