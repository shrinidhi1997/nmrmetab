"""Safe project files: a zip holding ``project.json`` (structure) and
``arrays.npz`` (numeric data, loaded with ``allow_pickle=False``).

Unlike pickle, opening a project can never execute code: only plain JSON
values, NumPy arrays, pandas tables and dataclasses/objects defined inside the
``nmrmetab`` package itself are rebuilt.
"""
from __future__ import annotations

import dataclasses
import importlib
import io
import json
import zipfile
from pathlib import Path, PurePath

import numpy as np
import pandas as pd

FORMAT = "nmrmetab-project"
VERSION = 1


class LegacyProjectError(ValueError):
    """The file is an old pickle-based project (can execute code when opened)."""


class _Writer:
    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}
        self.skipped: list[str] = []

    def _arr(self, a: np.ndarray):
        a = np.asarray(a)
        if a.dtype == object:
            return {"__objarray__": [self.enc(x) for x in a.ravel().tolist()], "shape": list(a.shape)}
        key = f"a{len(self.arrays)}"
        self.arrays[key] = a
        return {"__nd__": key}

    def enc(self, v, where="project"):
        if v is None or isinstance(v, (bool, str)):
            return v
        if v is pd.NA:
            return {"__na__": 1}
        if v is pd.NaT:
            return {"__nat__": 1}
        if isinstance(v, pd.Timestamp):
            return {"__ts__": v.isoformat()}
        if isinstance(v, (int, float)):
            return v
        if isinstance(v, np.generic):
            if np.iscomplexobj(v):
                return {"__complex__": [float(v.real), float(v.imag)]}
            if isinstance(v, (np.datetime64, np.timedelta64)):
                return {"__nd__": self._arr(np.asarray(v))["__nd__"]}
            return v.item()
        if isinstance(v, complex):
            return {"__complex__": [v.real, v.imag]}
        if isinstance(v, PurePath):
            return {"__path__": str(v)}
        if isinstance(v, np.ndarray):
            return self._arr(v)
        if isinstance(v, pd.DataFrame):
            return {"__df__": {
                "index": self._index(v.index), "columns": self._index(v.columns),
                "data": [self._series_values(v.iloc[:, j]) for j in range(v.shape[1])],
                "dtypes": [str(t) for t in v.dtypes]}}
        if isinstance(v, pd.Series):
            return {"__series__": {"index": self._index(v.index), "data": self._series_values(v),
                                   "dtype": str(v.dtype), "name": self.enc(v.name)}}
        if isinstance(v, pd.Index):
            return {"__index__": self._index(v)}
        if isinstance(v, tuple):
            return {"__tuple__": [self.enc(x, where) for x in v]}
        if isinstance(v, (list, set, frozenset)):
            return [self.enc(x, where) for x in v]
        if isinstance(v, dict):
            if all(isinstance(k, str) for k in v):
                return {"__map__": {k: self.enc(x, f"{where}.{k}") for k, x in v.items()}}
            return {"__dict__": [[self.enc(k), self.enc(x, where)] for k, x in v.items()]}
        cls = type(v)
        if cls.__module__.split(".")[0] == "nmrmetab":
            ref = f"{cls.__module__}:{cls.__qualname__}"
            if dataclasses.is_dataclass(v):
                fields = {f.name: self.enc(getattr(v, f.name), f"{where}.{f.name}") for f in dataclasses.fields(v)}
                return {"__obj__": ref, "fields": fields}
            if hasattr(v, "__dict__"):
                return {"__obj__": ref, "fields": {k: self.enc(x, f"{where}.{k}") for k, x in vars(v).items()}}
        self.skipped.append(f"{where} ({cls.__module__}.{cls.__qualname__})")
        return {"__skipped__": f"{cls.__module__}.{cls.__qualname__}"}

    def _series_values(self, s: pd.Series):
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or str(s.dtype) in ("string", "str"):
            return [self.enc(x) for x in s.tolist()]
        if isinstance(s.dtype, np.dtype):
            return self._arr(s.to_numpy())
        return [self.enc(x) for x in s.tolist()]   # pandas extension dtypes (Int64, boolean ...)

    def _index(self, ix: pd.Index):
        if isinstance(ix, pd.MultiIndex):
            return {"multi": [self.enc(tuple(t)) for t in ix.tolist()], "names": [self.enc(n) for n in ix.names]}
        if isinstance(ix, pd.RangeIndex):
            return {"range": [ix.start, ix.stop, ix.step], "name": self.enc(ix.name)}
        vals = self._arr(ix.to_numpy()) if ix.dtype != object else [self.enc(x) for x in ix.tolist()]
        return {"values": vals, "dtype": str(ix.dtype), "name": self.enc(ix.name)}


class _Reader:
    def __init__(self, arrays):
        self.arrays = arrays

    def dec(self, v):
        if isinstance(v, list):
            return [self.dec(x) for x in v]
        if not isinstance(v, dict):
            return v
        if "__nd__" in v:
            return self.arrays[v["__nd__"]]
        if "__objarray__" in v:
            a = np.empty(len(v["__objarray__"]), dtype=object)
            a[:] = [self.dec(x) for x in v["__objarray__"]]
            return a.reshape(v["shape"])
        if "__map__" in v:
            return {k: self.dec(x) for k, x in v["__map__"].items()}
        if "__dict__" in v:
            return {_hashable(self.dec(k)): self.dec(x) for k, x in v["__dict__"]}
        if "__tuple__" in v:
            return tuple(self.dec(x) for x in v["__tuple__"])
        if "__complex__" in v:
            return complex(*v["__complex__"])
        if "__path__" in v:
            return Path(v["__path__"])
        if "__skipped__" in v:
            return None
        if "__na__" in v:
            return pd.NA
        if "__nat__" in v:
            return pd.NaT
        if "__ts__" in v:
            return pd.Timestamp(v["__ts__"])
        if "__series__" in v:
            d = v["__series__"]
            s = pd.Series(self._values(d["data"]), index=self._index(d["index"]), name=self.dec(d["name"]))
            return _astype(s, d["dtype"])
        if "__index__" in v:
            return self._index(v["__index__"])
        if "__df__" in v:
            d = v["__df__"]
            cols = self._index(d["columns"])
            idx = self._index(d["index"])
            df = pd.DataFrame({j: self._values(c) for j, c in enumerate(d["data"])}, index=idx)
            df.columns = cols
            for j, t in enumerate(d["dtypes"]):
                df.isetitem(j, _astype(df.iloc[:, j], t))
            return df
        if "__obj__" in v:
            return self._obj(v["__obj__"], v["fields"])
        raise ValueError(f"unknown entry in project file: {list(v)[:3]}")

    def _values(self, d):
        x = self.dec(d)
        return x if isinstance(x, np.ndarray) else list(x)

    def _index(self, d):
        if "multi" in d:
            return pd.MultiIndex.from_tuples([self.dec(t) for t in d["multi"]], names=[self.dec(n) for n in d["names"]])
        if "range" in d:
            return pd.RangeIndex(*d["range"], name=self.dec(d["name"]))
        ix = pd.Index(self._values(d["values"]), name=self.dec(d["name"]))
        try:
            return ix.astype(d["dtype"]) if str(ix.dtype) != d["dtype"] else ix
        except (TypeError, ValueError):
            return ix

    def _obj(self, ref, fields):
        mod, _, qual = ref.partition(":")
        if mod.split(".")[0] != "nmrmetab":
            raise ValueError(f"project refers to a class outside nmrmetab: {ref}")
        obj = importlib.import_module(mod)
        for part in qual.split("."):
            obj = getattr(obj, part)
        if not isinstance(obj, type):
            raise ValueError(f"not a class: {ref}")
        inst = obj.__new__(obj)
        vals = {k: self.dec(x) for k, x in fields.items()}
        if dataclasses.is_dataclass(obj):
            for f in dataclasses.fields(obj):           # fields added in newer versions get their defaults
                if f.name not in vals:
                    if f.default is not dataclasses.MISSING:
                        vals[f.name] = f.default
                    elif f.default_factory is not dataclasses.MISSING:
                        vals[f.name] = f.default_factory()
        for k, x in vals.items():
            object.__setattr__(inst, k, x)
        return inst


def _hashable(k):
    return tuple(_hashable(x) for x in k) if isinstance(k, list) else k


def _astype(s: pd.Series, dtype: str) -> pd.Series:
    if str(s.dtype) == dtype:
        return s
    try:
        return s.astype(dtype)
    except (TypeError, ValueError):
        return s


def save_project(payload: dict, path) -> list[str]:
    """Write ``payload`` to ``path``; returns descriptions of values that could not be stored."""
    w = _Writer()
    doc = {"format": FORMAT, "version": VERSION, "data": w.enc(payload)}
    buf = io.BytesIO()
    np.savez_compressed(buf, **w.arrays)
    tmp = Path(str(path) + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", json.dumps(doc))
        z.writestr("arrays.npz", buf.getvalue())
    tmp.replace(path)
    return w.skipped


def load_project(path) -> dict:
    """Read a project written by :func:`save_project` (never executes code)."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        raise LegacyProjectError(f"{path.name} was saved by an older nmrmetab version (pickle format)")
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
        if doc.get("format") != FORMAT:
            raise ValueError(f"{path.name} is not an nmrmetab project")
        raw = z.read("arrays.npz") if "arrays.npz" in z.namelist() else b""
        arrays = {}
        if raw:
            with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
                arrays = {k: npz[k] for k in npz.files}
    return _Reader(arrays).dec(doc["data"])


def load_legacy_pickle(path) -> dict:
    """Old pickle projects. Only call this for files the user created themselves."""
    import pickle
    with open(path, "rb") as fh:
        return pickle.load(fh)  # noqa: S301 - explicit user confirmation required by the caller
