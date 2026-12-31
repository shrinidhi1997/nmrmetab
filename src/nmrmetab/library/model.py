"""Reference compound library model.

A compound is described by *signal clusters* (one per chemically distinct
proton group), Chenomx-style:

* ``ppm``      cluster centre (1H)
* ``nH``       number of protons (sets the cluster's area -> quantitative)
* ``lines``    multiplet pattern as ``[[offset_hz, rel_intensity], ...]``
  (offsets in Hz from the centre; intensities sum to 1). Taken from the
  experimental BMRB transition list when available, otherwise simulated
  first-order from the bonding topology.
* ``c_ppm``    shift of the attached carbon (-> HSQC peak); ``ch_type``
  CH/CH2/CH3 (edited-HSQC sign)
* ``tol``      allowed shift tolerance (ppm); larger for pH-sensitive groups
* ``exch``     exchangeable proton (OH/NH) -- ignored by default

Plus 13C shifts, COSY (2-3 bond H-H) and TOCSY (same spin system) cluster
pairs for 2D matching.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Cluster:
    ppm: float
    nH: float
    lines: list = field(default_factory=lambda: [[0.0, 1.0]])
    atoms: list = field(default_factory=list)
    mult: str = "s"
    exch: bool = False
    c_ppm: float | None = None
    ch_type: str | None = None
    tol: float = 0.03
    ph_sensitive: bool = False


@dataclass
class Compound:
    id: str
    name: str
    clusters: list[Cluster] = field(default_factory=list)
    formula: str = ""
    mw: float | None = None
    inchi: str = ""
    smiles: str = ""
    kegg: str = ""
    pubchem: str = ""
    chebi: str = ""
    hmdb: str = ""
    ecoli: bool = False
    field_mhz: float = 500.0
    ph: float | None = None
    source: str = "BMRB"
    c13: list = field(default_factory=list)       # [[atom, ppm], ...]
    cosy: list = field(default_factory=list)      # [[i, j], ...] cluster indices
    tocsy: list = field(default_factory=list)
    tags: list = field(default_factory=list)      # e.g. ["standard", "in-house"]
    solvent: str = "D2O"                          # D2O/H2O (aqueous), DMSO, CDCl3, ...
    organisms: list = field(default_factory=list)  # KEGG organism codes, e.g. ["eco", "hsa"]
    hsqc_exp: list = field(default_factory=list)   # experimental HSQC peaks [[h_ppm, c_ppm], ...]

    @property
    def aqueous(self) -> bool:
        return self.solvent.upper() in ("D2O", "H2O", "H2O/D2O", "WATER", "BUFFER", "")

    # ------------------------------------------------------------------ helpers
    def visible_clusters(self, include_exchangeable: bool = False,
                         ppm_range: tuple[float, float] = (-0.5, 10.5)) -> list[Cluster]:
        lo, hi = ppm_range
        return [c for c in self.clusters if (include_exchangeable or not c.exch)
                and lo <= c.ppm <= hi]

    @property
    def total_protons(self) -> float:
        return float(sum(c.nH for c in self.clusters if not c.exch))

    @property
    def group_key(self) -> str:
        """Identity key for de-duplication: InChI formula + connectivity + H
        layers (stereo layers dropped -- NMR does not distinguish enantiomers);
        falls back to the normalised name."""
        if self.inchi and "/" in self.inchi:
            layers = self.inchi.split("/")
            # keep connectivity, H and relative stereo (/t: diastereomers differ in NMR);
            # drop /m and /s so that enantiomers (D/L) share a key, and /t of a single centre so
            # that a racemate / unspecified form (no /t) shares it too
            keep = [layers[1]] + [x for x in layers[2:] if x[:1] in ("c", "h")
                                  or x[:1] == "t" and x.count("-") + x.count("+") > 1]
            return "/".join(keep)
        return " ".join(self.name.lower().replace("_", " ").replace("-", " ").split())

    def hsqc_peaks(self) -> list[tuple[float, float, float, str, int]]:
        """(h_ppm, c_ppm, nH, ch_type, cluster index) for carbon-bound clusters.

        Assignment-derived pairs are used when available; otherwise the
        experimental HSQC peak list from the source database (cluster index -1)."""
        out = [(c.ppm, c.c_ppm, c.nH, c.ch_type or "", i) for i, c in enumerate(self.clusters)
               if c.c_ppm is not None and not c.exch]
        if not out and self.hsqc_exp:
            out = [(float(h), float(cc), 1.0, "", -1) for h, cc in self.hsqc_exp]
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Compound":
        d = dict(d)
        d["clusters"] = [Cluster(**c) for c in d.get("clusters", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


class Library:
    """Collection of :class:`Compound` with lookup and filtering."""

    def __init__(self, compounds: list[Compound] | None = None, meta: dict | None = None):
        self.compounds: list[Compound] = list(compounds or [])
        self.meta = meta or {}
        self._index = {c.id: c for c in self.compounds}

    def __len__(self):
        return len(self.compounds)

    def __iter__(self):
        return iter(self.compounds)

    def __getitem__(self, key: str) -> Compound:
        if key in self._index:
            return self._index[key]
        hits = self.search(key)
        if hits:
            return hits[0]
        raise KeyError(key)

    def add(self, c: Compound, replace: bool = True):
        if c.id in self._index:
            if not replace:
                raise KeyError(f"duplicate id {c.id}")
            self.compounds[next(i for i, x in enumerate(self.compounds) if x.id == c.id)] = c   # same position
        else:
            self.compounds.append(c)
        self._index[c.id] = c

    def search(self, text: str) -> list[Compound]:
        """Name / id search; '-ate' and '-ic acid' forms are treated as synonyms."""
        def norm(s):
            import re
            s = s.lower().replace("_", " ").replace("-", " ")
            s = re.sub(r"\([+\-±rs,]*\)", " ", s)        # (+) (-) (R) (S)
            s = re.sub(r"[^a-z0-9 ,']", " ", s)
            s = " ".join(s.split())
            changed = True
            while changed:
                changed = False
                for pre in ("l ", "d ", "dl ", "alpha ", "beta "):
                    if s.startswith(pre):
                        s, changed = s[len(pre):], True
            return s

        t = norm(text)
        forms = {t}
        if t.endswith("ate"):
            forms.add(t[:-3] + "ic acid")
        if t.endswith("ic acid"):
            forms.add(t[:-7] + "ate")
        names = {c.id: norm(c.name) for c in self.compounds}
        exact = [c for c in self.compounds if names[c.id] in forms]
        ids = [c for c in self.compounds if c.id.lower() == t or c.kegg.lower() == t
               or c.hmdb.lower() == t]
        part = [c for c in self.compounds if c not in exact and c not in ids
                and any(f in names[c.id] for f in forms)]
        part.sort(key=lambda c: len(names[c.id]))
        return exact + ids + part

    def filter(self, ecoli_only: bool = False, names: list[str] | None = None,
               tags: list[str] | None = None, min_clusters: int = 1,
               dedupe: bool = False, organism=None, solvent: str | None = "aqueous",
               include_predicted: bool = True, panel: str | None = None) -> "Library":
        """Subset the library.

        ``organism``: KEGG code(s) such as ``"eco"``, ``"hsa"``, ``"sce"`` (see
        :mod:`nmrmetab.library.online`); ``solvent``: ``"aqueous"`` (default),
        ``"DMSO"``, ``"CDCl3"`` or ``None`` for all; ``panel``: a sample-type
        panel (urine, serum, ... see :mod:`nmrmetab.library.panels`).
        In-house standards always pass the organism / panel filters."""
        cs = self.compounds
        if solvent:
            if solvent == "aqueous":
                cs = [c for c in cs if c.aqueous or "in-house" in c.tags]
            else:
                cs = [c for c in cs if c.solvent.upper().startswith(solvent.upper())]
        if not include_predicted:
            cs = [c for c in cs if "predicted" not in c.tags]
        if ecoli_only:
            cs = [c for c in cs if c.ecoli or "in-house" in c.tags]
        if organism:
            orgs = {organism} if isinstance(organism, str) else set(organism)
            cs = [c for c in cs if orgs & set(c.organisms) or "in-house" in c.tags
                  or ("eco" in orgs and c.ecoli)]
        if panel:
            from .panels import panel_filter
            cs = panel_filter(cs, panel)
        if names:
            wanted = {n.lower() for n in names}
            cs = [c for c in cs if c.name.lower() in wanted or c.id.lower() in wanted]
        if tags:
            cs = [c for c in cs if set(tags) & set(c.tags)]
        cs = [c for c in cs if len(c.visible_clusters()) >= min_clusters or (min_clusters <= 1 and c.hsqc_exp)]
        if dedupe:
            best: dict[str, Compound] = {}
            for c in cs:
                k = c.group_key
                def rank(x):
                    return ("in-house" in x.tags, "nH-estimated" not in x.tags,
                            "peak-list-only" not in x.tags, len(x.visible_clusters()))
                if k not in best or rank(c) > rank(best[k]):
                    best[k] = c
            cs = list(best.values())
        return Library(cs, dict(self.meta))

    def to_peak_table(self, include_exchangeable: bool = False) -> pd.DataFrame:
        rows = []
        for c in self.compounds:
            for i, cl in enumerate(c.visible_clusters(include_exchangeable)):
                rows.append({"compound_id": c.id, "compound_name": c.name, "cluster": i,
                             "ppm": cl.ppm, "nH": cl.nH, "mult": cl.mult, "c_ppm": cl.c_ppm,
                             "tol": cl.tol, "ecoli": c.ecoli})
        return pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"id": c.id, "name": c.name, "n_clusters": len(c.visible_clusters()),
                              "nH": c.total_protons, "formula": c.formula, "kegg": c.kegg,
                              "ecoli": c.ecoli, "solvent": c.solvent,
                              "organisms": ",".join(c.organisms), "source": c.source,
                              "tags": ",".join(c.tags)}
                             for c in self.compounds])

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        path = Path(path)
        payload = {"meta": self.meta, "compounds": [c.to_dict() for c in self.compounds]}
        raw = json.dumps(payload, separators=(",", ":")).encode()
        if path.suffix == ".gz":
            with gzip.open(path, "wb", compresslevel=9) as fh:
                fh.write(raw)
        else:
            path.write_bytes(raw)
        return path

    @classmethod
    def load(cls, path) -> "Library":
        path = Path(path)
        raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
        d = json.loads(raw)
        return cls([Compound.from_dict(c) for c in d["compounds"]], d.get("meta", {}))

    def merge(self, other: "Library") -> "Library":
        out = Library(list(self.compounds), dict(self.meta))
        for c in other:
            out.add(c)
        return out


def default_library_path() -> Path:
    return Path(str(resources.files("nmrmetab") / "data" / "bmrb_library.json.gz"))


_DEFAULT: Library | None = None


def load_default_library() -> Library:
    """The bundled BMRB-derived library (cached after first load)."""
    global _DEFAULT
    if _DEFAULT is None:
        p = default_library_path()
        if not p.exists():
            raise FileNotFoundError(
                "Bundled library not found. Build it with: nmrmetab library build --bmrb-cache <dir>")
        _DEFAULT = Library.load(p)
    return _DEFAULT


def user_library_dir() -> Path:
    d = Path.home() / ".nmrmetab"
    d.mkdir(exist_ok=True)
    return d


def multiplet_from_lines(lines) -> str:
    n = len(lines)
    return {1: "s", 2: "d", 3: "t", 4: "q"}.get(n, "m")


def binomial_lines(n_neighbors: int, j_hz: float = 7.0) -> list[list[float]]:
    from math import comb

    n = int(min(max(n_neighbors, 0), 8))
    w = np.array([comb(n, k) for k in range(n + 1)], float)
    w /= w.sum()
    offs = (np.arange(n + 1) - n / 2.0) * j_hz
    return [[float(o), float(x)] for o, x in zip(offs, w)]


def _norm_name(n: str) -> str:
    import re
    n = re.sub(r"\([+\-±rs,]*\)", " ", n.lower().replace("_", " ").replace("-", " "))
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    return " ".join(w for w in n.split() if w not in ("l", "d", "dl"))


def user_library_files() -> list[Path]:
    """Extra libraries in ~/.nmrmetab (HMDB import, in-house standards, BMRB updates ...)."""
    return sorted(p for p in user_library_dir().glob("*.json.gz"))


def load_all_libraries(include_user: bool = True, extra: list | None = None,
                       organisms: bool = True, include_unnamed: bool = False) -> Library:
    """Bundled BMRB library + every user library (+ ``extra`` files), with the
    organism annotations fetched earlier (cached KEGG data) applied."""
    import pickle
    base = load_default_library()
    # independent copy of the cached bundled library (pickle round trip: ~3x faster than deepcopy)
    lib = Library(pickle.loads(pickle.dumps(list(base), pickle.HIGHEST_PROTOCOL)), dict(base.meta))
    files = (user_library_files() if include_user else []) + [Path(e) for e in (extra or [])]
    for f in files:
        try:
            other = Library.load(f)
        except Exception:
            continue
        if f.name == "bmrb_library.json.gz":  # updated BMRB build replaces the bundled one
            lib = other
            continue
        for c in other:
            # entries known only by an accession number (e.g. 'HMDB0001234') cannot be
            # reported meaningfully and their crude peak lists cause false hits
            if not include_unnamed and c.name.strip().upper() == c.id.strip().upper():
                continue
            lib.add(c)
    # give imported entries without InChI the identity of a same-named compound
    # so that de-duplication merges them (e.g. HMDB vs BMRB 'L-Alanine')
    by_name = {}
    for c in lib:
        if c.inchi:
            by_name.setdefault(_norm_name(c.name), c)
    for c in lib:
        if not c.inchi:
            m = by_name.get(_norm_name(c.name))
            if m is not None:
                c.inchi = m.inchi
                c.kegg = c.kegg or m.kegg
    if organisms:
        try:
            from .online import apply_cached_organisms
            apply_cached_organisms(lib)
        except Exception:
            pass
    return lib
