"""Reading vendor formats.

Supported (via nmrglue where possible):

* Bruker raw FID (``fid``) and 2D ``ser`` -- digital filter removed
* Bruker processed data (``pdata/N/1r[,1i]`` and ``2rr``)
* Varian / Agilent (``fid`` + ``procpar``)
* JCAMP-DX (``.dx``, ``.jdx``) -- spectrum or FID
* NMRPipe (``.fid``, ``.ft``, ``.ft1``, ``.ft2``)
* Magritek Spinsolve folders
* Plain text / CSV two-column ``ppm, intensity``

``read(path)`` auto-detects the format. ``find_experiments(root)`` scans a
directory tree (Bruker data is often nested several folders deep) and
returns a table of everything it recognises.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .spectrum import Spectrum1D, Spectrum2D

try:  # nmrglue is a hard dependency but keep the import error readable
    import nmrglue as ng
except ImportError as exc:  # pragma: no cover
    raise ImportError("nmrglue is required: pip install nmrglue") from exc


# --------------------------------------------------------------------------- helpers
_EXPERIMENT_PATTERNS = [
    (r"hsqc", "HSQC"), (r"hmbc", "HMBC"), (r"hmqc", "HMQC"), (r"cosy", "COSY"),
    (r"mlev|dipsi|tocsy|clmlev", "TOCSY"), (r"noesy", "NOESY"), (r"roesy", "ROESY"),
    (r"jres", "JRES"), (r"cpmg", "CPMG"), (r"zgpg|zgdc|deptq?|jmod|udeft", "13C"),
]


def classify_pulprog(pulprog: str, ndim: int, nucleus: str = "1H") -> str:
    p = (pulprog or "").lower()
    for pat, name in _EXPERIMENT_PATTERNS:
        if re.search(pat, p):
            if name == "NOESY" and ndim == 1:
                return "1H-NOESY1D"
            if name == "TOCSY" and ndim == 1:
                return "1H-1D"
            return name
    if ndim == 1:
        if nucleus.upper().endswith("C") and "13" in nucleus:
            return "13C"
        if "pr" in p or "presat" in p or "es" in p:
            return "1H-WS"
        return "1H-1D"
    return "2D"


def _clean(v):
    if isinstance(v, (bytes, bytearray)):
        return v.decode(errors="ignore")
    if isinstance(v, str):
        return v.strip().strip("<>")
    return v


def _bruker_params(acq: dict) -> dict:
    p = {
        "sw_hz": float(acq.get("SW_h", 0.0)),
        "sf": float(acq.get("SFO1", acq.get("BF1", 600.0))),
        "bf": float(acq.get("BF1", acq.get("SFO1", 600.0))),
        "o1_hz": float(acq.get("O1", 0.0)),
        "nucleus": _clean(acq.get("NUC1", "1H")),
        "ns": int(acq.get("NS", 1)),
        "rg": float(acq.get("RG", 1.0)),
        "td": int(acq.get("TD", 0)),
        "pulprog": _clean(acq.get("PULPROG", "")),
        "temperature_k": float(acq.get("TE", 298.0)),
        "solvent": _clean(acq.get("SOLVENT", "")),
    }
    pulses = acq.get("P")
    if isinstance(pulses, (list, tuple)) and len(pulses) > 1:
        p["p1_us"] = float(pulses[1])
    p["car_ppm"] = p["o1_hz"] / p["bf"] if p["bf"] else 4.7
    return p


def _sample_name(exp_dir: Path) -> str:
    parent = exp_dir.parent.name
    return parent if not exp_dir.name.isdigit() else f"{parent}"


# ----------------------------------------------------------------------- Bruker 1D/2D
def read_bruker(path: str | os.PathLike, processed: bool = False, procno: int = 1,
                sample_id: str | None = None):
    """Read a Bruker experiment directory (the folder holding ``acqus``).

    ``processed=True`` reads ``pdata/<procno>`` (TopSpin-processed data)
    instead of the raw FID.  A ``pdata/N`` directory may also be passed
    directly.
    """
    path = Path(path)
    if path.parent.name == "pdata":  # given pdata/N
        procno = int(path.name)
        path = path.parent.parent
        processed = True
    if not (path / "acqus").exists():
        raise FileNotFoundError(f"No Bruker 'acqus' in {path}")
    sid = sample_id or _sample_name(path)
    is2d = (path / "ser").exists() and (path / "acqu2s").exists()
    if processed:
        return _read_bruker_pdata(path, procno, sid, is2d)
    if is2d:
        return _read_bruker_ser(path, sid)
    dic, data = ng.bruker.read(str(path))
    data = ng.bruker.remove_digital_filter(dic, data)
    params = _bruker_params(dic["acqus"])
    params.update(sample_id=sid, path=str(path), expno=path.name, format="bruker-fid",
                  experiment=classify_pulprog(params["pulprog"], 1, params["nucleus"]))
    s = Spectrum1D(np.asarray(data, dtype=complex), params, domain="time")
    s.log("read", path=str(path), format="bruker-fid")
    return s


def _read_bruker_pdata(path: Path, procno: int, sid: str, is2d: bool):
    pdir = path / "pdata" / str(procno)
    acq = ng.bruker.read_acqus_file(str(path)) if hasattr(ng.bruker, "read_acqus_file") else {}
    if not is2d:
        dic, data = ng.bruker.read_pdata(str(pdir), scale_data=True)
        imag = None
        if (pdir / "1i").exists():
            try:
                _, imag = ng.bruker.read_pdata(str(pdir), bin_files=["1i"], scale_data=True)
            except Exception:
                imag = None
        procs = dic["procs"]
        acqd = dic.get("acqus", {}) or acq.get("acqus", {})
        params = _bruker_params(acqd) if acqd else {}
        sf = float(procs["SF"])
        sw = float(procs["SW_p"])
        params.update(sw_hz=sw, sf=sf, sample_id=sid, path=str(path), expno=path.name,
                      format="bruker-pdata", procno=procno)
        params["car_ppm"] = float(procs["OFFSET"]) - (sw / sf) / 2.0
        params.setdefault("pulprog", "")
        params["experiment"] = classify_pulprog(params.get("pulprog", ""), 1,
                                                params.get("nucleus", "1H"))
        arr = np.asarray(data, dtype=float)
        if imag is not None and np.shape(imag) == arr.shape:
            arr = arr + 1j * np.asarray(imag, dtype=float)
        s = Spectrum1D(arr, params, domain="freq")
        s.ppm = s.make_ppm_axis()
        s.log("read", path=str(pdir), format="bruker-pdata")
        return s
    dic, data = ng.bruker.read_pdata(str(pdir), scale_data=True)
    procs, proc2s = dic["procs"], dic["proc2s"]
    acqd = dic.get("acqus", {})
    params = {"sample_id": sid, "path": str(path), "expno": path.name, "format": "bruker-pdata",
              "pulprog": _clean(acqd.get("PULPROG", "")) if acqd else ""}
    for dim, pr in (("f2", procs), ("f1", proc2s)):
        sf, sw = float(pr["SF"]), float(pr["SW_p"])
        params[dim] = {"sf": sf, "sw_hz": sw, "car_ppm": float(pr["OFFSET"]) - (sw / sf) / 2,
                       "nucleus": _clean(pr.get("AXNUC", ""))}
    params["experiment"] = classify_pulprog(params["pulprog"], 2)
    s = Spectrum2D(np.asarray(data, dtype=float), params, domain="freq")
    s.make_axes()
    s.log("read", path=str(pdir), format="bruker-pdata-2d")
    return s


def _read_bruker_ser(path: Path, sid: str) -> Spectrum2D:
    dic, data = ng.bruker.read(str(path))
    data = ng.bruker.remove_digital_filter(dic, data)
    acq, acq2 = dic["acqus"], dic["acqu2s"]
    f2 = _bruker_params(acq)
    sfo_f1 = float(acq2.get("SFO1", 150.0))
    bf_f1 = float(acq2.get("BF1", sfo_f1))
    sw_f1_ppm = float(acq2.get("SW", 0.0))
    f1 = {"sf": sfo_f1, "sw_hz": sw_f1_ppm * sfo_f1, "nucleus": _clean(acq2.get("NUC1", "")),
          "car_ppm": float(acq2.get("O1", 0.0)) / bf_f1 if bf_f1 else 0.0,
          "td": int(acq2.get("TD", data.shape[0])), "fnmode": int(acq2.get("FnMODE", 0))}
    # In acqu2s NUC1 is the F1 nucleus for heteronuclear experiments; carrier for
    # 13C in an HSQC is O2 of the direct acqus.
    pulprog = f2["pulprog"]
    exp = classify_pulprog(pulprog, 2)
    if exp in ("HSQC", "HMBC", "HMQC"):
        o2 = float(acq.get("O2", 0.0))
        bf2 = float(acq.get("BF2", sfo_f1))
        f1["car_ppm"] = o2 / bf2 if bf2 else f1["car_ppm"]
        f1["nucleus"] = _clean(acq.get("NUC2", "13C"))
        f1["sf"] = float(acq.get("SFO2", sfo_f1))
        f1["sw_hz"] = sw_f1_ppm * f1["sf"]
    else:
        f1["nucleus"] = f2["nucleus"]
        f1["car_ppm"] = f2["car_ppm"]
    params = {"sample_id": sid, "path": str(path), "expno": path.name, "format": "bruker-ser",
              "pulprog": pulprog, "experiment": exp, "f1": f1, "f2": f2,
              "ns": f2["ns"], "rg": f2["rg"]}
    s = Spectrum2D(np.asarray(data, dtype=complex), params, domain="time")
    s.log("read", path=str(path), format="bruker-ser")
    return s


# ------------------------------------------------------------------ other formats
def read_varian(path) -> Spectrum1D:
    dic, data = ng.varian.read(str(path))
    udic = ng.varian.guess_udic(dic, data)
    d = udic[udic["ndim"] - 1]
    pp = dic.get("procpar", {})

    def val(k, default):
        try:
            return float(pp[k]["values"][0])
        except Exception:
            return default

    sf = val("sfrq", d["obs"])
    params = {"sw_hz": val("sw", d["sw"]), "sf": sf, "nucleus": d.get("label", "1H"),
              "ns": int(val("nt", 1)), "rg": val("gain", 1.0), "car_ppm": 4.7,
              "sample_id": Path(path).stem, "path": str(path), "format": "varian",
              "experiment": "1H-1D"}
    s = Spectrum1D(np.asarray(data, dtype=complex).reshape(-1)[: data.shape[-1]], params, "time")
    s.log("read", path=str(path), format="varian")
    return s


def read_jcamp(path) -> Spectrum1D:
    dic, data = ng.jcampdx.read(str(path))
    udic = ng.jcampdx.guess_udic(dic, data)
    d = udic[0]

    def first(key, default=None):
        v = dic.get(key)
        if isinstance(v, list):
            v = v[0]
        return v if v is not None else default

    is_fid = "FID" in str(first("DATATYPE", first("DATA TYPE", ""))).upper()
    if isinstance(data, list):
        arr = np.asarray(data[0]) + 1j * np.asarray(data[1])
    else:
        arr = np.asarray(data, dtype=float)
    sf = float(d.get("obs") or first(".OBSERVEFREQUENCY", 600.0) or 600.0)
    params = {"sf": sf, "sw_hz": float(d.get("sw") or 0.0), "nucleus": first(".OBSERVENUCLEUS", "1H"),
              "sample_id": Path(path).stem, "path": str(path), "format": "jcamp-dx",
              "experiment": "1H-1D"}
    if is_fid:
        params["car_ppm"] = float(d.get("car") or 0.0) / sf if d.get("car") else 4.7
        s = Spectrum1D(arr.astype(complex), params, "time")
    else:
        firstx, lastx = float(first("FIRSTX", 0.0)), float(first("LASTX", 0.0))
        units = str(first("XUNITS", "PPM")).upper()
        if "HZ" in units:
            firstx, lastx = firstx / sf, lastx / sf
        ppm = np.linspace(firstx, lastx, arr.size)
        if ppm[0] < ppm[-1]:
            ppm, arr = ppm[::-1], arr[::-1]
        params["sw_hz"] = abs(ppm[0] - ppm[-1]) * sf * arr.size / max(arr.size - 1, 1)
        params["car_ppm"] = (ppm[0] + ppm[-1]) / 2
        s = Spectrum1D(arr, params, "freq", ppm=ppm)
    s.log("read", path=str(path), format="jcamp-dx")
    return s


def read_pipe(path) -> Spectrum1D | Spectrum2D:
    dic, data = ng.pipe.read(str(path))
    udic = ng.pipe.guess_udic(dic, data)
    ndim = udic["ndim"]
    if ndim == 1:
        d = udic[0]
        uc = ng.pipe.make_uc(dic, data)
        freq = not d["time"]
        params = {"sf": d["obs"], "sw_hz": d["sw"], "car_ppm": d["car"] / d["obs"] if d["obs"] else 0,
                  "sample_id": Path(path).stem, "path": str(path), "format": "nmrpipe",
                  "nucleus": d["label"], "experiment": "1H-1D"}
        s = Spectrum1D(np.asarray(data), params, "freq" if freq else "time",
                       ppm=uc.ppm_scale() if freq else None)
    else:
        params = {"sample_id": Path(path).stem, "path": str(path), "format": "nmrpipe",
                  "experiment": "2D"}
        for i, dim in ((0, "f1"), (1, "f2")):
            d = udic[i]
            params[dim] = {"sf": d["obs"], "sw_hz": d["sw"], "nucleus": d["label"],
                           "car_ppm": d["car"] / d["obs"] if d["obs"] else 0}
        freq = not udic[1]["time"]
        s = Spectrum2D(np.asarray(data), params, "freq" if freq else "time")
        if freq:
            s.ppm_f1 = ng.pipe.make_uc(dic, data, dim=0).ppm_scale()
            s.ppm_f2 = ng.pipe.make_uc(dic, data, dim=1).ppm_scale()
    s.log("read", path=str(path), format="nmrpipe")
    return s


def read_spinsolve(path) -> Spectrum1D:
    dic, data = ng.spinsolve.read(str(path))
    udic = ng.spinsolve.guess_udic(dic, data)
    d = udic[0]
    params = {"sf": d["obs"], "sw_hz": d["sw"], "car_ppm": d["car"] / d["obs"] if d["obs"] else 4.7,
              "sample_id": Path(path).name, "path": str(path), "format": "spinsolve",
              "nucleus": d["label"], "experiment": "1H-1D"}
    s = Spectrum1D(np.asarray(data, dtype=complex), params, "time")
    s.log("read", path=str(path), format="spinsolve")
    return s


def read_text(path, sf: float = 600.0) -> Spectrum1D:
    """Two-column text/CSV: ppm, intensity (header optional)."""
    arr = None
    for delim in (",", "\t", None, ";"):
        try:
            arr = np.genfromtxt(str(path), delimiter=delim, comments="#", invalid_raise=False)
            arr = arr[~np.isnan(arr).any(axis=1)] if arr.ndim == 2 else None
            if arr is not None and arr.shape[1] >= 2 and len(arr) > 10:
                break
        except Exception:
            arr = None
    if arr is None:
        raise ValueError(f"Could not parse {path} as two-column ppm/intensity text")
    ppm, y = arr[:, 0], arr[:, 1]
    if ppm[0] < ppm[-1]:
        ppm, y = ppm[::-1], y[::-1]
    params = {"sf": sf, "sw_hz": abs(ppm[0] - ppm[-1]) * sf * len(ppm) / (len(ppm) - 1),
              "car_ppm": (ppm[0] + ppm[-1]) / 2, "sample_id": Path(path).stem,
              "path": str(path), "format": "text", "experiment": "1H-1D", "nucleus": "1H"}
    s = Spectrum1D(y.astype(float), params, "freq", ppm=ppm.astype(float))
    s.log("read", path=str(path), format="text")
    return s


# --------------------------------------------------------------------- dispatcher
def detect_format(path) -> str:
    p = Path(path)
    if p.is_dir():
        if (p / "acqus").exists():
            return "bruker"
        if p.parent.name == "pdata" and (p / "procs").exists():
            return "bruker-pdata"
        if (p / "procpar").exists():
            return "varian"
        if (p / "acqu.par").exists() or (p / "data.1d").exists():
            return "spinsolve"
        raise ValueError(f"Unrecognised data directory: {p}")
    ext = p.suffix.lower()
    if ext in (".dx", ".jdx", ".jcamp"):
        return "jcamp"
    if ext in (".fid", ".ft", ".ft1", ".ft2", ".pipe"):
        return "pipe"
    if ext in (".csv", ".txt", ".tsv", ".dat"):
        return "text"
    if p.name in ("fid", "ser") and (p.parent / "acqus").exists():
        return "bruker"
    raise ValueError(f"Unrecognised file format: {p}")


def read(path, processed: bool = False, sample_id: str | None = None, **kw):
    """Read any supported file/directory, auto-detecting the format."""
    fmt = detect_format(path)
    p = Path(path)
    if fmt == "bruker":
        if p.is_file():
            p = p.parent
        return read_bruker(p, processed=processed, sample_id=sample_id, **kw)
    if fmt == "bruker-pdata":
        return read_bruker(p, processed=True, sample_id=sample_id)
    reader = {"varian": read_varian, "jcamp": read_jcamp, "pipe": read_pipe,
              "spinsolve": read_spinsolve, "text": read_text}[fmt]
    s = reader(p)
    if sample_id:
        s.params["sample_id"] = sample_id
    return s


def find_experiments(root, include_2d: bool = True) -> list[dict]:
    """Recursively list NMR experiments below ``root``.

    Returns dicts with keys: path, format, ndim, experiment, pulprog,
    sample_id, has_pdata, sf, nucleus.
    """
    out: list[dict] = []
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "pdata"]
        fs = set(filenames)
        d = Path(dirpath)
        if "acqus" in fs and ("fid" in fs or "ser" in fs):
            try:
                acq = ng.bruker.read_jcamp(str(d / "acqus"))
            except Exception:
                continue
            ndim = 2 if ("ser" in fs and "acqu2s" in fs) else 1
            if ndim == 2 and not include_2d:
                continue
            pulprog = _clean(acq.get("PULPROG", ""))
            nuc = _clean(acq.get("NUC1", "1H"))
            out.append({
                "path": str(d), "format": "bruker", "ndim": ndim,
                "experiment": classify_pulprog(pulprog, ndim, nuc),
                "pulprog": pulprog, "sample_id": _sample_name(d), "expno": d.name,
                "has_pdata": (d / "pdata" / "1" / ("2rr" if ndim == 2 else "1r")).exists(),
                "sf": float(acq.get("SFO1", 0.0)), "nucleus": nuc,
                "ns": int(acq.get("NS", 0)),
            })
        elif "procpar" in fs and "fid" in fs:
            out.append({"path": str(d), "format": "varian", "ndim": 1, "experiment": "1H-1D",
                        "pulprog": "", "sample_id": d.name, "expno": "", "has_pdata": False,
                        "sf": 0.0, "nucleus": "1H", "ns": 0})
        for f in filenames:
            if f.lower().endswith((".dx", ".jdx")):
                out.append({"path": str(d / f), "format": "jcamp", "ndim": 1,
                            "experiment": "1H-1D", "pulprog": "", "sample_id": Path(f).stem,
                            "expno": "", "has_pdata": False, "sf": 0.0, "nucleus": "1H", "ns": 0})
    # disambiguate duplicate sample ids
    seen: dict[str, int] = {}
    for e in out:
        seen[e["sample_id"]] = seen.get(e["sample_id"], 0) + 1
    for e in out:
        if seen[e["sample_id"]] > 1 and e["expno"]:
            e["sample_id"] = f"{e['sample_id']}_e{e['expno']}"
    seen2: dict[str, int] = {}
    for e in out:
        k = e["sample_id"]
        if k in seen2:
            seen2[k] += 1
            e["sample_id"] = f"{k}_{seen2[k]}"
        else:
            seen2[k] = 0
    return out
