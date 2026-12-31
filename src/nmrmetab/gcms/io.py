"""GC-MS data reading/writing: ANDI/AIA netCDF (.cdf), mzML, mzXML, CSV and
Agilent ChemStation (DATA.MS in a .D folder).

Vendor raw files (Thermo .raw, Agilent MassHunter / Bruker .d, Sciex .wiff ...)
are converted on the fly through ProteoWizard msconvert (see
:mod:`nmrmetab.gcms.convert`; cached in ``~/.nmrmetab/converted``). Shimadzu
.qgd runs must be exported as AIA/netCDF first.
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
    _matrix: tuple | None = field(default=None, repr=False)
    _flat: tuple | None = field(default=None, repr=False, compare=False)
    _columns: tuple | None = field(default=None, repr=False, compare=False)

    def __getstate__(self):          # caches are rebuilt on demand, never pickled
        d = {**self.__dict__, "_matrix": None, "_flat": None, "_prep": None, "_columns": None}
        if self.params.get("_disk"):
            d["mz"] = d["intensity"] = None        # the data stay in their file
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self.params.get("_disk") and self.mz is None:
            self._map()

    def _map(self):
        """Attach the data file: Windows reads the parts that are used and can drop them
        again, so many open runs do not fill the memory."""
        a = np.load(self.params["_disk"], mmap_mode="r")
        n = np.load(str(self.params["_disk"])[:-4] + "_n.npy")
        flat, ptr = np.asarray(a), np.r_[0, np.cumsum(n)]
        self.mz = [flat[0, i:j] for i, j in zip(ptr[:-1], ptr[1:])]
        self.intensity = [flat[1, i:j] for i, j in zip(ptr[:-1], ptr[1:])]

    def to_disk(self, folder) -> "Chromatogram":
        """Light copy whose data points live in a file in ``folder``."""
        import os
        import uuid
        c = self.light()
        n = np.array([len(m) for m in c.mz], np.int64)
        path = os.path.join(str(folder), uuid.uuid4().hex + ".npy")
        a = np.empty((2, int(n.sum())), np.float32)
        if a.size:
            np.concatenate(c.mz, out=a[0]); np.concatenate(c.intensity, out=a[1])
        np.save(path, a)
        np.save(path[:-4] + "_n.npy", n)
        d = Chromatogram(c.rt, [], [], c.sample_id, {**c.params, "_disk": path}, list(c.history))
        d._map()
        return d

    def flat(self):
        """(m/z of all points, intensities, points per scan), cached."""
        if self._flat is None or self._flat[3] != id(self.mz):
            n = np.array([len(m) for m in self.mz], np.int64)
            mz = np.concatenate(self.mz) if n.sum() else np.zeros(0, np.float32)
            it = np.concatenate(self.intensity) if n.sum() else np.zeros(0, np.float32)
            self._flat = (mz, it, n, id(self.mz))
        return self._flat[:3]

    def _per_scan_sum(self, w, n) -> np.ndarray:
        out = np.zeros(n.size)
        ne = n > 0
        if ne.any():
            out[ne] = np.add.reduceat(np.asarray(w, np.float64), (np.cumsum(n) - n)[ne])
        return out

    @property
    def n_scans(self) -> int:
        return len(self.rt)

    def compact(self) -> "Chromatogram":
        """Store all scans in two contiguous float32 buffers (the per-scan arrays
        become views): about half the memory of float64 arrays and far fewer
        Python objects - matters for 20,000-scan runs and many runs at once."""
        if self.params.get("_compact"):
            return self
        n = [len(m) for m in self.mz]
        if n:
            off = np.cumsum(n)[:-1]
            mzb = np.concatenate([np.asarray(m, np.float32) for m in self.mz]) if sum(n) else np.zeros(0, np.float32)
            itb = np.concatenate([np.asarray(y, np.float32) for y in self.intensity]) if sum(n) else np.zeros(0, np.float32)
            self.mz = np.split(mzb, off)
            self.intensity = np.split(itb, off)
        self.rt = np.asarray(self.rt, float)
        self.params["_compact"] = True
        return self

    def light(self) -> "Chromatogram":
        """Unit-mass (nominal) copy without the cached ion matrix: enough for
        display, XIC and gap filling after peak detection, at a fraction of the
        memory of a full-resolution run (important when many runs are open)."""
        if self.params.get("_light"):
            return self
        mzs, its = [], []
        for m, y in zip(self.mz, self.intensity):
            if not len(m):
                mzs.append(np.zeros(0, np.float32)); its.append(np.zeros(0, np.float32))
                continue
            k = np.floor(np.asarray(m, float) + 0.3).astype(np.int32)
            u, inv = np.unique(k, return_inverse=True)
            s = np.zeros(u.size, np.float32)
            np.add.at(s, inv, np.asarray(y, np.float32))
            keep = s > 0
            mzs.append(u[keep].astype(np.float32)); its.append(s[keep])
        c = Chromatogram(np.asarray(self.rt, float), mzs, its, self.sample_id, dict(self.params), list(self.history))
        c.params["_light"] = True
        c.params.pop("_compact", None)
        return c.compact()

    def buffers(self):
        """(m/z buffer, intensity buffer, scan start offsets) of a compacted run."""
        self.compact()
        n = np.array([len(m) for m in self.mz], int)
        starts = np.concatenate([[0], np.cumsum(n)[:-1]]) if n.size else np.zeros(0, int)
        if n.size and n.sum():
            return (np.concatenate(self.mz), np.concatenate(self.intensity), starts, n)
        return np.zeros(0, np.float32), np.zeros(0, np.float32), starts, n

    def bpc(self) -> np.ndarray:
        """Base peak chromatogram (largest intensity of every scan)."""
        return np.array([float(np.max(y)) if len(y) else 0.0 for y in self.intensity])

    def base_peak_mz(self) -> np.ndarray:
        return np.array([float(m[int(np.argmax(y))]) if len(y) else np.nan for m, y in zip(self.mz, self.intensity)])

    def xic(self, mzs, tol: float = 0.5) -> np.ndarray:
        """Extracted ion chromatogram summed over several m/z values (each +- tol)."""
        out = np.zeros(self.n_scans)
        for mz in np.atleast_1d(mzs):
            out += self.eic(float(mz), tol)
        return out

    def mz_range_tic(self, lo: float | None = None, hi: float | None = None, exclude_mz=None) -> np.ndarray:
        """TIC restricted to lo <= m/z <= hi, optionally without some nominal masses."""
        ex = np.asarray(sorted({int(x) for x in exclude_mz}), int) if exclude_mz else None
        lo = -np.inf if lo is None else lo
        hi = np.inf if hi is None else hi
        out = np.zeros(self.n_scans)
        for i, (m, y) in enumerate(zip(self.mz, self.intensity)):
            if not len(m):
                continue
            m = np.asarray(m)
            k = (m >= lo) & (m <= hi)
            if ex is not None:
                k &= ~np.isin(np.floor(m + 0.3).astype(int), ex)
            out[i] = float(np.sum(np.asarray(y)[k]))
        return out

    def average_spectrum(self, i0: int, i1: int, background: tuple | None = None, decimals: int = 1):
        """Spectrum averaged over scans i0..i1 (inclusive), optionally minus the
        average over ``background`` = (j0, j1); m/z merged at ``decimals``."""
        def avg(a, b):
            a, b = max(0, int(a)), min(self.n_scans - 1, int(b))
            if b < a:
                a, b = b, a
            ms = [np.asarray(self.mz[k], float) for k in range(a, b + 1)]
            ys = [np.asarray(self.intensity[k], float) for k in range(a, b + 1)]
            if not ms or not sum(len(m) for m in ms):
                return {}
            m = np.round(np.concatenate(ms), decimals)
            y = np.concatenate(ys)
            u, inv = np.unique(m, return_inverse=True)
            s = np.zeros(u.size)
            np.add.at(s, inv, y)
            return dict(zip(u, s / (b - a + 1)))
        d = avg(i0, i1)
        if background is not None:
            bg = avg(*background)
            d = {k: v - bg.get(k, 0.0) for k, v in d.items()}
        if not d:
            return np.zeros(0), np.zeros(0)
        m = np.array(sorted(d))
        y = np.array([d[k] for k in m])
        keep = y > 0
        return m[keep], y[keep]

    @property
    def rt_min(self) -> np.ndarray:
        return np.asarray(self.rt) / 60.0

    def tic(self, exclude_mz=None) -> np.ndarray:
        """Total ion current; ``exclude_mz``: nominal masses left out (e.g. 40, 44, bleed ions)."""
        mz, it, n = self.flat()
        if not exclude_mz:
            return self._per_scan_sum(it, n)
        ex = np.asarray(sorted({int(x) for x in exclude_mz}), int)
        return self._per_scan_sum(np.where(np.isin(np.floor(mz + 0.3).astype(int), ex), 0, it), n)

    def nominal_matrix(self, mz_min: int | None = None, mz_max: int | None = None):
        """(masses, M) with M[scan, k] = summed intensity at nominal mass masses[k]
        (unit mass binning, m/z rounded with a -0.3 offset as for EI quadrupoles)."""
        if self._matrix is not None and mz_min is None and mz_max is None:
            return self._matrix
        allmz = np.concatenate([np.asarray(m, float) for m in self.mz if len(m)]) if self.n_scans else np.array([])
        lo = int(mz_min if mz_min is not None else (np.floor(allmz.min() + 0.3) if allmz.size else 1))
        hi = int(mz_max if mz_max is not None else (np.floor(allmz.max() + 0.7) if allmz.size else 2))
        masses = np.arange(lo, hi + 1)
        M = np.zeros((self.n_scans, masses.size), np.float32)   # float32: half the memory
        n = np.array([len(m) for m in self.mz], np.int64)
        if allmz.size:               # in blocks of scans: vectorised, small temporary arrays
            ints = np.concatenate([np.asarray(y, float) for y in self.intensity if len(y)])
            ends = np.cumsum(n)
            for a in range(0, self.n_scans, 2000):
                b = min(a + 2000, self.n_scans)
                s0, s1 = int(ends[a] - n[a]), int(ends[b - 1])
                k = np.floor(allmz[s0:s1] + 0.3).astype(np.int64) - lo
                ok = (k >= 0) & (k < masses.size)
                cell = np.repeat(np.arange(b - a), n[a:b])[ok] * masses.size + k[ok]
                M[a:b] = np.bincount(cell, weights=ints[s0:s1][ok],
                                     minlength=(b - a) * masses.size).reshape(b - a, masses.size)
        if mz_min is None and mz_max is None:
            self._matrix = (masses, M)
        return masses, M

    def eic(self, mz: float, tol: float = 0.5) -> np.ndarray:
        if self.params.get("_light"):         # unit masses: look the columns up instead of scanning all points
            if self._columns is None or self._columns[1] != id(self.mz):
                from scipy import sparse
                m, it, n = self.flat()
                k = np.asarray(m, np.int64)
                ptr = np.r_[0, np.cumsum(n)]
                shape = (n.size, int(k.max(initial=0)) + 1)
                self._columns = (sparse.csr_matrix((np.asarray(it, np.float32), k, ptr), shape=shape).tocsc(), id(self.mz))
                self._flat = None
            C = self._columns[0]
            a, b = max(0, int(np.ceil(mz - tol))), min(C.shape[1], int(np.floor(mz + tol)) + 1)
            out = np.zeros(C.shape[0])
            s, e = (C.indptr[a], C.indptr[b]) if b > a else (0, 0)
            np.add.at(out, C.indices[s:e], C.data[s:e])
            return out
        m, it, n = self.flat()
        return self._per_scan_sum(np.where(np.abs(m - mz) <= tol, it, 0), n)

    def spectrum_at(self, scan: int):
        return np.asarray(self.mz[scan], float), np.asarray(self.intensity[scan], float)


# --------------------------------------------------------------------- readers
def read_gcms(path, sample_id: str | None = None) -> Chromatogram:
    p = Path(path)
    from .convert import is_chemstation, is_vendor, to_open_format
    if is_chemstation(p):
        c = read_chemstation(p / "DATA.MS")
        c.sample_id = sample_id or p.stem
        c.params["path"] = str(p)
        return c.compact()
    if is_vendor(p):
        src = p
        c = read_gcms(to_open_format(p), sample_id=sample_id or p.stem)
        c.params["raw_path"] = str(src)
        return c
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
    return c.compact()


def read_chemstation(path) -> Chromatogram:
    """Agilent ChemStation ``DATA.MS`` (GC-MSD).

    Big-endian file: the header holds the number of scans, the position of the first scan and
    of an index with position, time (ms) and total ion current of every scan. A scan holds pairs of
    m/z x 20 and an intensity packed as 14-bit mantissa and 2-bit exponent (base 8). The sums of
    the decoded scans are compared with the stored total ion current, so a file of another layout is
    refused instead of being read wrongly (single scans may deviate: clipped signals)."""
    b = Path(path).read_bytes()
    bad = ValueError(f"{Path(path).parent.name}/{Path(path).name}: not a readable ChemStation GC-MS file - export "
                     "the run as AIA/netCDF (File > Export > AIA) and open the .cdf file")
    if len(b) < 0x200 or b[:4] != b"\x012\x00\x00":
        raise bad
    n = int.from_bytes(b[0x116:0x11A], "big")
    index = int.from_bytes(b[0x104:0x108], "big") * 2 - 2
    if not n or index <= 0 or index + 12 * n > len(b):
        raise bad
    table = np.frombuffer(b, ">u4", 3 * n, index).reshape(n, 3).astype(np.int64)
    words = np.frombuffer(b, ">u2", len(b) // 2)
    mzs, its, off = [], [], 0
    for pos, ms, tic in table:
        w = pos - 1                              # positions count 16-bit words from 1
        if w < 0 or w + 9 > words.size or w + 9 + 2 * int(words[w + 6]) > words.size:
            raise bad
        a = words[w + 9:w + 9 + 2 * int(words[w + 6])]
        mz, packed = a[::2] / 20.0, a[1::2]
        y = (packed & 0x3FFF) * 8.0 ** (packed >> 14)
        off += abs(float(y.sum()) - tic) > 0.02 * tic + 50
        o = np.argsort(mz, kind="stable")
        mzs.append(mz[o])
        its.append(y[o])
    if off > 0.05 * n:
        raise bad
    return Chromatogram(table[:, 1] / 1000.0, mzs, its, params={"format": "Agilent ChemStation", "path": str(path)})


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


_CV_RE = re.compile(rb"<cvParam\b[^>]*>")
_ACC_RE = re.compile(rb'accession="([^"]+)"')
_VAL_RE = re.compile(rb'value="([^"]*)"')
_UNIT_RE = re.compile(rb'unit(?:Name|Accession)="([^"]*)"')


def _read_mzml_fast(path) -> Chromatogram | None:
    """Fast mzML reader: plain byte searches over a memory-mapped file (no XML
    tree), float32 arrays. Returns None for unusual files (numpress, no MS1),
    which then go through the full XML parser."""
    import mmap
    rts, mzs, its = [], [], []
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = 0
        find = data.find
        while True:
            a = find(b"<spectrum ", pos)
            if a < 0:
                break
            b = find(b"</spectrum>", a)
            if b < 0:
                break
            pos = b + 11
            block = data[a:b]
            k = block.find(b"<binaryDataArrayList")
            head = block[:k] if k >= 0 else block
            level, rt = 1, None
            for cv in _CV_RE.findall(head):
                if b"MS:1000511" in cv:
                    v = _VAL_RE.search(cv)
                    level = int(float(v.group(1))) if v and v.group(1) else 1
                elif b"MS:1000016" in cv:
                    rt = float(_VAL_RE.search(cv).group(1))
                    u = _UNIT_RE.search(cv)
                    u = (u.group(1) if u else b"").lower()
                    if b"min" in u or u == b"uo:0000031":
                        rt *= 60.0
            if level != 1 or rt is None or k < 0:
                continue
            arrays = {}
            q = k
            while True:
                s0 = block.find(b"<binaryDataArray ", q)
                if s0 < 0:
                    s0 = block.find(b"<binaryDataArray>", q)
                if s0 < 0:
                    break
                s1 = block.find(b"</binaryDataArray>", s0)
                if s1 < 0:
                    break
                q = s1 + 18
                bda = block[s0:s1]
                if b"MS:1002312" in bda or b"MS:1002313" in bda or b"MS:1002314" in bda:
                    return None                     # numpress: full parser
                kind = "mz" if b"MS:1000514" in bda else ("int" if b"MS:1000515" in bda else None)
                if kind is None:
                    continue
                t0 = bda.find(b"<binary>")
                t1 = bda.find(b"</binary>", t0)
                raw = base64.b64decode(bda[t0 + 8:t1]) if (t0 >= 0 and t1 > t0) else b""
                if raw and b"MS:1000574" in bda:
                    raw = zlib.decompress(raw)
                dt = np.dtype("<f4" if b"MS:1000521" in bda else "<f8")
                arrays[kind] = np.frombuffer(raw, dt).astype(np.float32)
            if "mz" not in arrays:
                continue
            rts.append(rt)
            mzs.append(arrays["mz"])
            its.append(arrays["int"] if "int" in arrays else np.zeros_like(arrays["mz"]))
    if not rts:
        return None
    o = np.argsort(rts, kind="stable")
    return Chromatogram(np.asarray(rts)[o], [mzs[i] for i in o], [its[i] for i in o], params={"format": "mzml"})


def read_mzml(path) -> Chromatogram:
    """mzML (PSI): MS1 spectra only; scan start time in minutes or seconds."""
    try:
        c = _read_mzml_fast(path)
        if c is not None:
            return c
    except (ValueError, OSError, AttributeError):
        pass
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
    """Runs under ``root``: open formats (.cdf/.mzML/.mzXML) and vendor raw
    files/folders (.raw, .d, .wiff). A vendor run that already has an exported
    open-format copy next to it (same name) is listed once (the open copy)."""
    from .convert import VENDOR_DIR_EXT, VENDOR_FILE_EXT
    root = Path(root)
    if root.is_file() or root.suffix.lower() in VENDOR_DIR_EXT:
        return [root]
    out = []

    def walk(d: Path):
        for p in sorted(d.iterdir()):
            ext = p.suffix.lower()
            if p.is_dir():
                if ext in VENDOR_DIR_EXT:
                    inner = [f for f in p.iterdir() if f.suffix.lower() in (".cdf", ".mzml", ".mzxml")]
                    out.append(inner[0] if inner else p)
                elif not p.name.startswith("."):
                    walk(p)
            elif ext in (".cdf", ".mzml", ".mzxml") or (ext in VENDOR_FILE_EXT and ext != ".qgd"):
                out.append(p)
    walk(root)
    opened = {(p.parent, p.stem.lower()) for p in out if p.suffix.lower() in (".cdf", ".mzml", ".mzxml")}
    return [p for p in out if p.suffix.lower() in (".cdf", ".mzml", ".mzxml")
            or (p.parent, p.stem.lower()) not in opened]

