"""EI mass-spectral libraries (MSP format) and public sources.

Public, freely downloadable sources supported by :func:`fetch_library`:

* ``fiehnlib``  MoNA "RTX5 FiehnLib" - ~1,100 TMS-derivatised primary metabolites
  with Fiehn retention indices (the standard for GC-TOF metabolomics).
* ``mona-gcms`` MoNA "GC-MS Spectra" - ~20,000 experimental EI spectra.
* ``mona-volatile`` MoNA volatile FiehnLib (~200 volatiles).
* ``mona-predicted`` MoNA predicted EI spectra (~10,000; tagged *predicted*).
* ``massbank``  MassBank Europe release, GC-EI records only.

Commercial libraries (NIST/EPA/NIH, Wiley) cannot be redistributed; export them
from NIST MS Search (lib2nist -> MSP) and import the MSP file. HMDB GC-MS
spectra must be downloaded in a browser (the site blocks scripts) and imported
with :func:`import_hmdb_spectra`.
"""
from __future__ import annotations

import gzip
import io
import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("nmrmetab")

GCMS_LIB_DIR = Path.home() / ".nmrmetab" / "gcms"

MONA = "https://mona.fiehnlab.ucdavis.edu/rest/downloads"
SOURCES = {
    "fiehnlib": {"label": "MoNA RTX5 FiehnLib (TMS metabolites + RI)", "mona": "RTX5 Fiehnlib"},
    "mona-gcms": {"label": "MoNA GC-MS spectra (experimental EI)", "mona": "GC-MS Spectra"},
    "mona-volatile": {"label": "MoNA Volatile FiehnLib", "mona": "Volatile FiehnLib"},
    "mona-predicted": {"label": "MoNA predicted EI spectra", "mona": "Predicted GCMS EI Spectral Library"},
    "mona-gc-hrms": {"label": "MoNA GC-HRMS EI library (honey bee and dairy compounds)",
                     "mona": "Experimental GC-HRMS EI Spectral Library for Honey Bee and Dairy Compounds"},
    "recetox-metabolome": {"label": "RECETOX Metabolome (EI, TMS/MeOX metabolites + RI; CC BY-NC)", "zenodo": "14291323"},
    "recetox-exposome": {"label": "RECETOX Exposome (EI, environmental chemicals + RI; CC BY-NC)", "zenodo": "14285896"},
    "massbank": {"label": "MassBank Europe (GC-EI records)",
                 "url": "https://api.github.com/repos/MassBank/MassBank-data/releases/latest"},
}

# Free libraries that cannot be fetched by a script; download them in a browser and
# import the MSP file (GUI "Import MSP..." or ``nmrmetab gcms import``).
MANUAL_SOURCES = {
    "gmd": {"label": "Golm Metabolome Database (GMD), MeOx-TMS metabolites with RI",
            "where": "http://gmd.mpimp-golm.mpg.de/download/ -> 'GMD_..._VAR5_ALK_MSP.txt' "
                     "(VAR5 column, alkane RI; also the MDN35 / FAME-RI files)",
            "why": "the server refuses automated downloads"},
    "nist-arus": {"label": "NIST recurrent unidentified GC-MS spectra (urine, food, essential oils)",
                  "where": "https://chemdata.nist.gov/dokuwiki/doku.php?id=chemdata:nist17:gcms_arus; "
                           "convert each folder to MSP with NIST Lib2NIST (free) before importing",
                  "why": "distributed in the binary NIST library format"},
    "cayman": {"label": "Cayman Spectral Library (forensic drug standards, EI)",
               "where": "https://www.caymanchem.com/spectrallibrary (free account; choose the NIST/MSP format)",
               "why": "requires a registered account"},
    "nist-commercial": {"label": "NIST/EPA/NIH or Wiley EI library (licensed)",
                        "where": "export from NIST MS Search with Lib2NIST -> MSP (text)",
                        "why": "commercial licence, cannot be redistributed"},
}
# libraries fetched by "download all" (the predicted library is opt-in)
OPEN_SOURCES = ["fiehnlib", "mona-gcms", "mona-volatile", "mona-gc-hrms", "recetox-metabolome", "recetox-exposome",
                "massbank"]


@dataclass
class MSEntry:
    name: str
    mz: np.ndarray
    intensity: np.ndarray
    ri: float | None = None
    ri_system: str | None = None          # kovats | fiehn | None
    formula: str = ""
    mw: float | None = None
    inchikey: str = ""
    cas: str = ""
    db_id: str = ""
    source: str = ""
    derivative: str = ""                  # e.g. "3 TMS"
    synonyms: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def base_peak(self) -> float:
        return float(self.mz[int(np.argmax(self.intensity))]) if self.mz.size else 0.0

    def top_ions(self, n=5) -> list:
        o = np.argsort(-self.intensity)[:n]
        return [int(round(self.mz[i])) for i in o]


class MSLibrary(list):
    """List of :class:`MSEntry` with search helpers and a cached search matrix."""

    def __init__(self, entries=(), name=""):
        super().__init__(entries)
        self.name = name
        self._cache = None

    def search_name(self, text: str) -> list:
        t = text.lower()
        return [e for e in self if t in e.name.lower() or any(t in s.lower() for s in e.synonyms)]

    def filter(self, include_predicted=True, derivatized: bool | None = None, sources=None) -> "MSLibrary":
        out = [e for e in self if (include_predicted or "predicted" not in e.tags)
               and (derivatized is None or bool(e.derivative or "TMS" in e.name.upper()) == derivatized)
               and (not sources or any(s.lower() in e.source.lower() for s in sources))]
        return MSLibrary(out, self.name)

    def merged(self, other) -> "MSLibrary":
        return MSLibrary(list(self) + list(other), self.name or getattr(other, "name", ""))

    def to_frame(self):
        import pandas as pd
        return pd.DataFrame([{"name": e.name, "formula": e.formula, "MW": e.mw, "RI": e.ri, "RI system": e.ri_system,
                              "derivative": e.derivative, "base peak": e.base_peak,
                              "top ions": " ".join(map(str, e.top_ions())), "n peaks": int(e.mz.size),
                              "InChIKey": e.inchikey, "source": e.source, "id": e.db_id} for e in self])


# --------------------------------------------------------------------- MSP
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _peak_numbers(line: str) -> list[float]:
    """m/z, intensity, m/z, intensity ... of one peak line. Annotations (quoted text, or a
    third column) contain digits too and must not be read as peaks."""
    if '"' in line:
        line = re.sub(r'"[^"]*("|$)', " ; ", line)
    out = []
    for part in re.split(r"[;\t]\s*(?=[\d.]+[\s:,]+[\d.])", line) if ";" in line else [line]:
        nums = _NUM.findall(part.replace(";", " ").replace(":", " "))
        words = re.search(r"[A-Za-z]{2,}|[\[\]?]", part)
        out.extend(float(x) for x in (nums[:2] if words else nums[: len(nums) // 2 * 2]))
    return out


def _ri_system(v: float | None) -> str | None:
    if v is None or not np.isfinite(v) or v <= 0:
        return None
    return "fiehn" if v > 20000 else "kovats"


def _parse_block(lines: list, source: str) -> MSEntry | None:
    meta, peaks, in_peaks = {}, [], False
    syn = []
    for ln in lines:
        if in_peaks:
            peaks.extend(_peak_numbers(ln))
            continue
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        k, v = k.strip().lower(), v.strip()
        if k == "num peaks":
            in_peaks = True
            continue
        if k == "synon" or k == "synonym":
            m = re.match(r"RI(?:\s*\(?\w+\)?)?\s*[:=]\s*([\d.]+)\s*$", v)
            if m and "retention_index" not in meta:     # GMD / NIST: "Synon: RI: 1234.5"
                meta["retention_index"] = m.group(1)
            elif not v.startswith("$:"):
                syn.append(v)
            continue
        meta[k] = v
    if "name" not in meta or len(peaks) < 2:
        return None
    arr = np.asarray(peaks[: len(peaks) // 2 * 2], float).reshape(-1, 2)
    arr = arr[arr[:, 1] > 0]
    if not arr.size:
        return None
    ri = None
    for key in ("retention_index", "retentionindex", "ri", "kovats_ri", "retention index"):
        if key in meta:
            m = _NUM.search(meta[key])
            if m:
                ri = float(m.group())
                break
    com = meta.get("comments", "") + " " + meta.get("comment", "")
    if ri is None:
        m = re.search(r"(?:retention index|kovats ri|ri)\s*=\s*([\d.]+)", com, re.I)
        if m:
            ri = float(m.group(1))
    deriv = ""
    m = re.search(r"derivatization type=([^\"]+)", com)
    if m:
        deriv = m.group(1).strip()
    elif re.search(r"\b\d*\s*TMS\b|TBDMS|MOX", meta["name"]):
        deriv = (re.search(r"(\d+\s*TMS|TBDMS|MeOX)", meta["name"]) or [None, "derivatised"])[0] or "derivatised"
    mw = None
    if "mw" in meta:
        m = _NUM.search(meta["mw"])
        mw = float(m.group()) if m else None
    tags = []
    if "predicted" in (source + com + meta.get("spectrum_type", "")).lower() or "in-silico" in com.lower():
        tags.append("predicted")
    return MSEntry(name=meta["name"], mz=arr[:, 0], intensity=arr[:, 1], ri=ri, ri_system=_ri_system(ri),
                   formula=meta.get("formula", ""), mw=mw, inchikey=meta.get("inchikey", ""),
                   cas=meta.get("casno", meta.get("cas#", meta.get("cas", ""))),
                   db_id=meta.get("db#", meta.get("id", meta.get("nistno", ""))), source=source,
                   derivative=deriv, synonyms=syn, tags=tags,
                   meta={k: v for k, v in meta.items() if k in ("instrument_type", "instrument", "spectrum_type",
                                                                 "ion_mode", "precursor_type")})


def _iter_blocks(text_lines, source, keep=None):
    block = []
    for ln in text_lines:
        ln = ln.rstrip("\r\n")
        if not ln.strip():
            if block:
                e = _parse_block(block, source)
                if e is not None and (keep is None or keep(e)):
                    yield e
                block = []
            continue
        block.append(ln)
    if block:
        e = _parse_block(block, source)
        if e is not None and (keep is None or keep(e)):
            yield e


def _open_text(path):
    p = Path(path)
    if p.suffix.lower() == ".zip":
        z = zipfile.ZipFile(p)
        name = next((n for n in z.namelist() if n.lower().endswith((".msp", ".txt", ".mgf"))), z.namelist()[0])
        return io.TextIOWrapper(z.open(name), encoding="utf8", errors="replace")
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "rt", encoding="utf8", errors="replace")
    return open(p, encoding="utf8", errors="replace")


def read_msp(path, source: str | None = None, keep=None) -> MSLibrary:
    """Read an MSP (NIST text) library; also .msp.gz and .zip containing an .msp."""
    p = Path(path)
    src = source or re.sub(r"\.(msp|txt)$", "", p.name.replace(".gz", "").replace(".zip", ""), flags=re.I)
    with _open_text(p) as fh:
        lib = MSLibrary(_iter_blocks(fh, src, keep), name=src)
    log.info("read %d spectra from %s", len(lib), p.name)
    return lib


def write_msp(lib, path) -> Path:
    p = Path(path)
    op = gzip.open if p.suffix.lower() == ".gz" else open
    with op(p, "wt", encoding="utf8") as fh:
        for e in lib:
            fh.write(f"Name: {e.name}\n")
            for s in e.synonyms:
                fh.write(f"Synon: {s}\n")
            if e.formula:
                fh.write(f"Formula: {e.formula}\n")
            if e.mw:
                fh.write(f"MW: {e.mw:g}\n")
            if e.inchikey:
                fh.write(f"InChIKey: {e.inchikey}\n")
            if e.cas:
                fh.write(f"CASNO: {e.cas}\n")
            if e.db_id:
                fh.write(f"DB#: {e.db_id}\n")
            if e.ri is not None:
                fh.write(f"Retention_index: {e.ri:g}\n")
            com = []
            if e.derivative:
                com.append(f'"derivatization type={e.derivative}"')
            if "predicted" in e.tags:
                com.append('"predicted spectrum"')
            if com:
                fh.write(f"Comments: {' '.join(com)}\n")
            fh.write(f"Num Peaks: {e.mz.size}\n")
            for m, y in zip(e.mz, e.intensity):
                fh.write(f"{m:g} {y:g}\n")
            fh.write("\n")
    return p


# --------------------------------------------------------------------- local store
def library_files() -> list[Path]:
    if not GCMS_LIB_DIR.exists():
        return []
    return sorted(p for p in GCMS_LIB_DIR.iterdir() if p.suffix.lower() in (".msp", ".gz", ".zip"))


def load_gcms_libraries(extra=None, sources=None) -> MSLibrary:
    """All libraries in ``~/.nmrmetab/gcms`` (+ ``extra`` files). The parsed spectra are
    kept in ``~/.nmrmetab/cache`` (reading 44,000 text spectra takes ~30 s, the cache ~2 s)."""
    files = library_files() + [Path(x) for x in (extra or [])]
    if not extra and not sources:
        return _cached(files)
    return _load(files, sources)


def _cached(files) -> MSLibrary:
    """Parsed libraries, re-read whenever a library file or the program version changes.
    The cache is written and read only by this program in the user's own profile."""
    import os
    import pickle
    from .. import __version__
    key = [__version__] + [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files]
    path = GCMS_LIB_DIR.parent / "cache" / "gcms_libraries.pkl"
    try:
        with open(path, "rb") as fh:
            if pickle.load(fh) == key:
                return pickle.load(fh)
    except FileNotFoundError:
        pass
    except Exception as exc:
        log.info("library cache not usable (%s) - reading the libraries again", exc)
    lib = _load(files, None)
    if len(lib) > 2000:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(key, fh)
                pickle.dump(lib, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except OSError as exc:
            log.info("library cache not written: %s", exc)
    return lib


def _load(files, sources) -> MSLibrary:
    lib = MSLibrary(name="GC-MS libraries")
    for f in files:
        if sources and not any(s.lower() in f.name.lower() for s in sources):
            continue
        try:
            lib.extend(read_msp(f))
        except Exception as exc:  # a broken file must not stop the others
            from .. import errorlog
            errorlog.record(exc, operation="reading a spectral library", item=str(f), level="warning")
    return lib


def import_library(path, name: str | None = None) -> Path:
    """Copy a user MSP library (NIST export, Golm, in-house ...) into the local store."""
    lib = read_msp(path, source=name)
    GCMS_LIB_DIR.mkdir(parents=True, exist_ok=True)
    out = GCMS_LIB_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', name or Path(path).stem)}.msp.gz"
    write_msp(lib, out)
    return out


def _download(url, dest: Path, progress=None, timeout=300) -> Path:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "nmrmetab"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if progress:
                progress(done // (1 << 20), max(total // (1 << 20), 1), f"downloading {dest.name}")
    return dest


def _mona_export_id(label: str) -> tuple[str, str]:
    import json
    import urllib.request
    req = urllib.request.Request(f"{MONA}/predefined", headers={"User-Agent": "nmrmetab"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    for e in d:
        if e.get("label", "").lower().endswith(label.lower()):
            m = e.get("mspExport") or {}
            if m.get("id"):
                return m["id"], m.get("exportFile", "mona.zip")
    raise RuntimeError(f"MoNA export '{label}' not found")


def _is_gc_ei(e: MSEntry) -> bool:
    it = (e.meta.get("instrument_type", "") + " " + e.meta.get("instrument", "")).upper()
    st = e.meta.get("spectrum_type", "").upper()
    return ("EI" in it and ("GC" in it or "EI-B" in it or "EI-TOF" in it or "EI-QQ" in it)) and st in ("", "MS1", "MS")


def tidy_recetox(entries) -> list:
    """'Tryptophan_4TMS' -> 'Tryptophan (4 TMS)', with the derivative filled in."""
    out = []
    for e in entries:
        m = re.search(r"_(?:(MEOX)_)?(\d*)_?(TMS|TBDMS)", e.name, re.I)
        if m:
            e.derivative = " ".join(x for x in ("MeOX" if m[1] else "", m[2], m[3].upper()) if x)
            iso = re.search(r"isomer\s*_?(\d+)", e.name, re.I)
            e.name = f"{e.name[:m.start()].strip(' _')} ({e.derivative}{', isomer ' + iso[1] if iso else ''})"
        out.append(e)
    return out


def fetch_library(key: str, progress=None) -> Path:
    """Download a public EI library into ``~/.nmrmetab/gcms``; returns the file."""
    if key not in SOURCES:
        raise KeyError(f"unknown source {key!r}; choose from {list(SOURCES)}")
    GCMS_LIB_DIR.mkdir(parents=True, exist_ok=True)
    src = SOURCES[key]
    tmp = GCMS_LIB_DIR / f"_{key}.download"
    out = GCMS_LIB_DIR / f"{key}.msp.gz"
    if "mona" in src:
        eid, _ = _mona_export_id(src["mona"])
        _download(f"{MONA}/retrieve/{eid}", tmp, progress)
        keep = None if key != "mona-gcms" else (lambda e: not e.meta.get("spectrum_type") or
                                                 e.meta.get("spectrum_type", "").upper() in ("MS1", "MS"))
        lib = read_msp(tmp.rename(tmp.with_suffix(".zip")) if zipfile.is_zipfile(tmp) else tmp,
                       source=src["label"].split(" (")[0], keep=keep)
        if key == "mona-predicted":
            for e in lib:
                e.tags.append("predicted")
    elif "zenodo" in src:
        from .. import repository
        ds = repository.describe(f"zenodo:{src['zenodo']}")
        repository.fetch(next(f for f in ds.files if f.name.lower().endswith(".msp")), tmp)
        lib = MSLibrary(tidy_recetox(read_msp(tmp, source=src["label"].split(" (")[0])))
    else:  # MassBank: latest GitHub release, NIST-format MSP, GC-EI only
        import json
        import urllib.request
        req = urllib.request.Request(src["url"], headers={"User-Agent": "nmrmetab"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rel = json.load(r)
        url = next(a["browser_download_url"] for a in rel["assets"] if a["name"].endswith("NISTformat.msp"))
        _download(url, tmp, progress, timeout=900)
        lib = read_msp(tmp, source=f"MassBank {rel.get('tag_name', '')}".strip(), keep=_is_gc_ei)
    write_msp(lib, out)
    for f in GCMS_LIB_DIR.glob(f"_{key}.*"):
        try:
            f.unlink()
        except OSError:
            pass
    log.info("saved %d spectra to %s", len(lib), out)
    return out


def fetch_all(keys=None, progress=None, skip_existing: bool = True) -> dict:
    """Download every open library (``OPEN_SOURCES``); returns key -> path or error text."""
    out = {}
    keys = list(keys or OPEN_SOURCES)
    for i, k in enumerate(keys):
        dest = GCMS_LIB_DIR / f"{k}.msp.gz"
        if skip_existing and dest.exists():
            out[k] = dest
            continue
        if progress:
            progress(i, len(keys), f"downloading {k}")
        try:
            out[k] = fetch_library(k)
        except Exception as exc:  # one failing source must not stop the others
            out[k] = f"failed: {exc}"
    return out


def import_hmdb_spectra(path, out_name="hmdb_gcms") -> Path:
    """Import HMDB GC-MS spectra (browser-downloaded zip of XML files, or a folder).

    HMDB's ``c-ms`` spectrum XML lists peaks as ``<c-ms-peak><mass-charge>``
    / ``<intensity>``; the compound name comes from the HMDB id unless a
    ``<compound-name>`` / ``<name>`` element is present."""
    import xml.etree.ElementTree as ET
    p = Path(path)
    entries = []

    def parse(data: bytes, fname: str):
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            return
        txt = {el.tag.split("}")[-1]: (el.text or "").strip() for el in root.iter()}
        mz = [float(x.text) for x in root.iter() if x.tag.endswith("mass-charge") and x.text]
        it = [float(x.text) for x in root.iter() if x.tag.endswith("intensity") and x.text]
        n = min(len(mz), len(it))
        if n < 3:
            return
        hid = txt.get("database-id") or txt.get("hmdb-id") or Path(fname).stem.split("_")[0]
        name = txt.get("compound-name") or txt.get("name") or hid
        pred = (txt.get("predicted") or "").lower() == "true" or "predicted" in fname.lower()
        deriv = txt.get("derivative-type") or txt.get("derivative-formula") or ""
        entries.append(MSEntry(name=name, mz=np.asarray(mz[:n]), intensity=np.asarray(it[:n]),
                               db_id=hid, source="HMDB", derivative=deriv,
                               tags=["predicted"] if pred else []))

    if p.is_dir():
        for f in p.rglob("*.xml"):
            parse(f.read_bytes(), f.name)
    elif zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.lower().endswith(".xml"):
                    parse(z.read(n), n)
    else:
        parse(p.read_bytes(), p.name)
    if not entries:
        raise ValueError("no GC-MS spectra found (expected HMDB c-ms XML files)")
    GCMS_LIB_DIR.mkdir(parents=True, exist_ok=True)
    out = GCMS_LIB_DIR / f"{out_name}.msp.gz"
    write_msp(MSLibrary(entries), out)
    return out
