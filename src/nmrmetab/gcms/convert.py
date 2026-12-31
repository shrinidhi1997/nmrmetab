"""Vendor raw file conversion (like ProteoWizard's MSConvert GUI).

Vendor formats are closed; their readers are Windows DLLs shipped by the
vendors inside ProteoWizard. nmrmetab therefore drives ProteoWizard's
``msconvert.exe`` (free; https://proteowizard.sourceforge.io) for

* Thermo ``.raw`` (ISQ, TSQ, Orbitrap/Exactive GC)
* Agilent MassHunter ``.d`` folders, Bruker ``.d`` folders
* Sciex ``.wiff``, Waters ``.raw`` folders, Shimadzu LC ``.lcd``

and converts the open formats (mzML, mzXML, ANDI/AIA netCDF, CSV) into each
other itself. Agilent ChemStation runs (``DATA.MS`` in a ``.D`` folder) are not
readable by msconvert; nmrmetab reads them itself. Shimadzu GCMSsolution
``.qgd`` must be exported as AIA/netCDF in the instrument software.

Converted runs are cached in ``~/.nmrmetab/converted`` (re-used while the raw
file is unchanged), so a raw file can be opened directly everywhere.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

OPEN_EXT = {".cdf", ".nc", ".mzml", ".mzxml", ".csv"}
VENDOR_FILE_EXT = {".raw": "Thermo raw", ".wiff": "Sciex WIFF", ".lcd": "Shimadzu LC", ".baf": "Bruker BAF",
                   ".qgd": "Shimadzu GCMSsolution"}
VENDOR_DIR_EXT = {".d": "Agilent / Bruker .d folder", ".raw": "Waters raw folder"}
NOT_MSCONVERT = {".qgd": "Shimadzu GCMSsolution .qgd cannot be converted outside GCMSsolution - export the run "
                         "as AIA/netCDF (File > Export > AIA) and open the .cdf file."}
FORMATS = {"mzML": ".mzML", "mzXML": ".mzXML", "netCDF (AIA)": ".cdf", "CSV (long)": ".csv"}
MSCONVERT_SETTING = {"path": None}   # set by the GUI / CLI (user choice)
DOWNLOAD_URL = "https://proteowizard.sourceforge.io/download.html"


def is_vendor(path) -> bool:
    p = Path(path)
    ext = p.suffix.lower()
    if p.is_dir():
        if ext == ".d":
            # ChemStation .D folders and those with an exported CDF are read directly
            return not is_chemstation(p) and not any(f.suffix.lower() in (".cdf", ".mzml", ".mzxml") for f in p.iterdir())
        return ext in VENDOR_DIR_EXT
    return ext in VENDOR_FILE_EXT


def is_chemstation(path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "DATA.MS").exists() and not (p / "AcqData").exists()


def find_msconvert(user_path: str | None = None) -> Path | None:
    """msconvert.exe from the user's setting, PATH or the usual ProteoWizard
    install folders (per-user %LOCALAPPDATA%\\Apps and Program Files)."""
    for c in (user_path, MSCONVERT_SETTING.get("path"), os.environ.get("NMRMETAB_MSCONVERT")):
        if c and Path(c).is_file():
            return Path(c)
        if c and Path(c).is_dir() and (Path(c) / "msconvert.exe").is_file():
            return Path(c) / "msconvert.exe"
    w = shutil.which("msconvert") or shutil.which("msconvert.exe")
    if w:
        return Path(w)
    roots = [Path(os.environ.get("LOCALAPPDATA", "")) / "Apps", Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
             Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))]
    hits = []
    for r in roots:
        if not r.is_dir():
            continue
        for d in r.glob("ProteoWizard*"):
            hits += list(d.glob("msconvert.exe")) + list(d.glob("*/msconvert.exe"))
    hits = sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0] if hits else None


def cache_dir() -> Path:
    d = Path.home() / ".nmrmetab" / "converted"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stamp(p: Path) -> str:
    st = p.stat()
    if p.is_dir():
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        mt = max([f.stat().st_mtime for f in p.rglob("*") if f.is_file()] or [st.st_mtime])
    else:
        size, mt = st.st_size, st.st_mtime
    return hashlib.sha1(f"{p.resolve()}|{size}|{int(mt)}".encode()).hexdigest()[:12]


def _run_msconvert(exe: Path, src: Path, out_dir: Path, fmt: str = "mzML", centroid: bool = False,
                   extra: list | None = None, timeout: float = 1800) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".mzXML" if fmt == "mzXML" else ".mzML"
    outfile = src.stem + ext
    cmd = [str(exe), str(src), "--mzXML" if fmt == "mzXML" else "--mzML", "-z", "--ignoreUnknownInstrumentError",
           "-o", str(out_dir), "--outfile", outfile]
    if centroid:
        cmd += ["--filter", "peakPicking vendor msLevel=1-"]
    cmd += list(extra or [])
    kw = {}
    if sys.platform.startswith("win"):
        kw["creationflags"] = 0x08000000   # CREATE_NO_WINDOW: no console flashing from the GUI
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    out = out_dir / outfile
    if r.returncode != 0 or not out.exists():
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        raise RuntimeError(f"msconvert failed for {src.name}: " + (" | ".join(msg[-4:]) or f"exit {r.returncode}"))
    return out


def to_open_format(path, msconvert: str | None = None, centroid: bool = False, use_cache: bool = True) -> Path:
    """Path of an open-format copy (mzML) of a vendor run, converting it once
    (cached). Open formats are returned unchanged."""
    p = Path(path)
    if not is_vendor(p):
        return p
    ext = p.suffix.lower()
    if ext in NOT_MSCONVERT:
        raise ValueError(NOT_MSCONVERT[ext])
    out_dir = cache_dir() / f"{p.stem}_{_stamp(p)}"
    target = out_dir / (p.stem + ".mzML")
    if use_cache and target.exists() and target.stat().st_size > 0:
        return target
    exe = find_msconvert(msconvert)
    if exe is None:
        raise FileNotFoundError(
            f"{p.name} is a vendor raw file ({VENDOR_FILE_EXT.get(ext) or VENDOR_DIR_EXT.get(ext, ext)}). "
            f"Converting it needs ProteoWizard msconvert (free): install it from {DOWNLOAD_URL} "
            "(Windows 64-bit installer), or choose msconvert.exe in GC-MS > Convert files..., then open the "
            "file again.")
    return _run_msconvert(exe, p, out_dir, "mzML", centroid)


def write_csv_long(c, path) -> Path:
    """Long CSV: rt_s, mz, intensity (one row per data point; read back by
    :func:`nmrmetab.gcms.io.read_csv_long`)."""
    import numpy as np
    import pandas as pd
    rt = np.concatenate([np.full(len(m), t) for t, m in zip(c.rt, c.mz)]) if c.n_scans else np.array([])
    df = pd.DataFrame({"rt_s": rt, "mz": np.concatenate(c.mz) if c.n_scans else [],
                       "intensity": np.concatenate(c.intensity) if c.n_scans else []})
    df.to_csv(path, index=False)
    return Path(path)


def write_mzml(c, path) -> Path:
    """Minimal mzML 1.1 writer (MS1 spectra, 64-bit float, zlib) for open-format
    exports of any readable run."""
    import base64
    import zlib

    import numpy as np
    path = Path(path)
    parts = ['<?xml version="1.0" encoding="utf-8"?>',
             '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">',
             '<cvList count="2"><cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology" '
             'URI="https://raw.githubusercontent.com/HUPO-PSI/psi-ms-CV/master/psi-ms.obo"/>'
             '<cv id="UO" fullName="Unit Ontology" URI="http://ontologies.berkeleybop.org/uo.obo"/></cvList>',
             '<fileDescription><fileContent><cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum"/>'
             '</fileContent></fileDescription>',
             '<softwareList count="1"><software id="nmrmetab" version="1"/></softwareList>',
             '<instrumentConfigurationList count="1"><instrumentConfiguration id="IC1"/></instrumentConfigurationList>',
             '<dataProcessingList count="1"><dataProcessing id="DP1"><processingMethod order="1" '
             'softwareRef="nmrmetab"><cvParam cvRef="MS" accession="MS:1000544" name="Conversion to mzML"/>'
             '</processingMethod></dataProcessing></dataProcessingList>',
             f'<run id="{c.sample_id}" defaultInstrumentConfigurationRef="IC1">',
             f'<spectrumList count="{c.n_scans}" defaultDataProcessingRef="DP1">']

    def enc(a):
        return base64.b64encode(zlib.compress(np.asarray(a, "<f8").tobytes())).decode()
    for i, (t, m, it) in enumerate(zip(c.rt, c.mz, c.intensity)):
        parts.append(
            f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="{len(m)}">'
            '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>'
            '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>'
            '<scanList count="1"><cvParam cvRef="MS" accession="MS:1000795" name="no combination"/><scan>'
            f'<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{t / 60:.6f}" '
            'unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>'
            '<binaryDataArrayList count="2">'
            '<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
            '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
            '<cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>'
            f'<binary>{enc(m)}</binary></binaryDataArray>'
            '<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
            '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
            '<cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>'
            f'<binary>{enc(it)}</binary></binaryDataArray></binaryDataArrayList></spectrum>')
    parts += ["</spectrumList>", "</run>", "</mzML>"]
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def convert(paths, out_dir, fmt: str = "mzML", msconvert: str | None = None, centroid: bool = False,
            progress=None) -> tuple[list, list]:
    """Convert runs (vendor raw or open formats) to ``fmt`` (a key of
    :data:`FORMATS`) in ``out_dir``. Returns (written paths, [(input, error)])."""
    from .io import read_gcms, write_andi
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {list(FORMATS)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done, failed = [], []
    paths = [Path(p) for p in paths]
    for i, p in enumerate(paths):
        if progress:
            progress(i, len(paths), p.name)
        try:
            ext = FORMATS[fmt]
            if is_vendor(p) and fmt in ("mzML", "mzXML"):
                exe = find_msconvert(msconvert)
                if exe is None:
                    to_open_format(p, msconvert)        # raises the helpful message
                done.append(_run_msconvert(exe, p, out_dir, fmt, centroid))
                continue
            src = to_open_format(p, msconvert, centroid)
            c = read_gcms(src, sample_id=p.stem)
            target = out_dir / (p.stem + ext)
            if fmt == "netCDF (AIA)":
                done.append(write_andi(c, target))
            elif fmt == "CSV (long)":
                done.append(write_csv_long(c, target))
            elif fmt == "mzML":
                done.append(write_mzml(c, target))
            else:   # mzXML from an open format: go through msconvert if present, else mzML
                exe = find_msconvert(msconvert)
                if exe is None:
                    raise FileNotFoundError("mzXML output needs msconvert; choose mzML or netCDF instead")
                if is_chemstation(p):
                    src = write_mzml(c, cache_dir() / (p.stem + ".mzML"))
                done.append(_run_msconvert(exe, Path(src), out_dir, "mzXML"))
        except Exception as exc:
            failed.append((str(p), str(exc)))
    if progress:
        progress(len(paths), len(paths), "done")
    return done, failed
