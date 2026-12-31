"""EI spectrum library search (NIST MS Search-style scores) and identification.

Scores (0-999, as in NIST MS Search):

* **match factor (MF)**: composite of the weighted dot product (intensity^0.6 x
  m/z^3 weighting, Stein & Scott 1994) and the ratio-of-adjacent-peaks term.
* **reverse match (RMF)**: same, but query peaks absent from the library
  spectrum are ignored (robust to co-eluting impurities).
* **retention-index penalty**: when both RI values are known (same RI system),
  the score is reduced by ``ri_penalty`` per RI unit outside ``ri_window``.

Confidence combines MF/RMF and RI agreement; MSI level 2 = MF >= 800 and RI
agrees, level 3 = spectral match only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MZ_MAX = 1000


@dataclass
class MatchConfig:
    mz_power: float = 1.3           # Stein & Scott weights for EI identity search
    int_power: float = 0.53
    top_hits: int = 5
    prefilter: int = 200            # candidates passed from the fast dot product to the composite score
    min_match: int = 600            # hits below this match factor are not reported
    ri_window: float = 20.0         # tolerance (Kovats units; x100 for Fiehn RI)
    ri_penalty: float = 2.0         # score points per unit outside the window
    use_ri: bool = True
    mz_min: int = 35                # ignore low masses (air/water/CO2) in both spectra
    include_predicted: bool = True
    min_library_ions: int = 0       # drop sparse library records (< n ions at m/z >= mz_min); 5 is a good value
    ignore_mz: tuple = ()           # masses removed from the data (air, bleed): also ignored in the library
    mw_check: bool = False          # reject hits contradicted by query ions above the library MW


def _weighted(mz, it, cfg: MatchConfig) -> np.ndarray:
    v = np.zeros(MZ_MAX + 1)
    k = np.floor(np.asarray(mz, float) + 0.3).astype(int)
    ok = (k >= cfg.mz_min) & (k <= MZ_MAX)
    if cfg.ignore_mz:
        ok &= ~np.isin(k, np.asarray(cfg.ignore_mz, int))
    np.maximum.at(v, k[ok], np.asarray(it, float)[ok])
    if v.max() > 0:
        v = v / v.max() * 999
    w = v ** cfg.int_power * np.arange(MZ_MAX + 1) ** cfg.mz_power
    w[v <= 0] = 0
    return w


class LibraryIndex:
    """Precomputed, normalised library matrix for fast searching."""

    def __init__(self, library, cfg: MatchConfig | None = None, scope=None):
        self.cfg = cfg or MatchConfig()
        self.scope = scope
        lib = list(library)
        keep = np.ones(len(lib), bool)
        if scope is not None and getattr(scope, "active", False):
            from .scope import scope_mask
            m = scope_mask(library, scope)
            if scope.mode == "restrict":
                keep &= m
        else:
            m = np.ones(len(lib), bool)
        for i, e in enumerate(lib):
            if not self.cfg.include_predicted and "predicted" in e.tags:
                keep[i] = False
            elif self.cfg.min_library_ions and \
                    int((np.asarray(e.mz) >= self.cfg.mz_min).sum()) < self.cfg.min_library_ions:
                keep[i] = False
        self.entries = [e for e, k in zip(lib, keep) if k]
        self.in_scope = m[keep]
        from scipy import sparse
        self.Wn, self.norm = self._matrix()
        self.ri = np.array([e.ri if e.ri is not None else np.nan for e in self.entries])
        self.ri_sys = np.array([e.ri_system or "" for e in self.entries])

    def __len__(self):
        return len(self.entries)

    def _matrix(self):
        """Normalised weighted spectra (sparse, one row per entry) and their norms."""
        from scipy import sparse
        cfg, n = self.cfg, len(self.entries)
        shape = (n, MZ_MAX + 1)
        size = np.array([len(e.mz) for e in self.entries], np.int64)
        if not n or not size.sum():
            return sparse.csr_matrix(shape, dtype=np.float32), np.zeros(n)
        row = np.repeat(np.arange(n), size)
        mz = np.concatenate([np.asarray(e.mz, float) for e in self.entries])
        it = np.concatenate([np.asarray(e.intensity, float) for e in self.entries])
        k = np.floor(mz + 0.3).astype(np.int64)
        ok = (k >= cfg.mz_min) & (k <= MZ_MAX) & (it > 0)
        if cfg.ignore_mz:
            ok &= ~np.isin(k, np.asarray(cfg.ignore_mz, int))
        row, k, it = row[ok], k[ok], it[ok]
        key = row * (MZ_MAX + 1) + k                     # largest value per entry and mass
        o = np.lexsort((-it, key))
        key, it = key[o], it[o]
        first = np.r_[True, key[1:] != key[:-1]] if key.size else np.zeros(0, bool)
        key, it = key[first], it[first]
        row, k = key // (MZ_MAX + 1), key % (MZ_MAX + 1)
        top = np.zeros(n)
        np.maximum.at(top, row, it)
        w = (it / top[row] * 999) ** cfg.int_power * k.astype(float) ** cfg.mz_power
        norm = np.sqrt(np.bincount(row, w ** 2, minlength=n))
        return sparse.csr_matrix(((w / norm[row]).astype(np.float32), (row, k)), shape=shape), norm

    def weighted(self, j: int, ignore=()) -> np.ndarray:
        """Weighted library spectrum on the nominal-mass axis, without the masses ``ignore``."""
        a, b = self.Wn.indptr[j], self.Wn.indptr[j + 1]
        v = np.zeros(MZ_MAX + 1)
        v[self.Wn.indices[a:b]] = self.Wn.data[a:b] * self.norm[j]
        if len(ignore):
            v[np.asarray(ignore, int)] = 0
        return v


def _dot(u, l):
    nu, nl = np.linalg.norm(u), np.linalg.norm(l)
    return float(u @ l / (nu * nl)) if nu > 0 and nl > 0 else 0.0


def _ratio(u, l):
    """Stein & Scott ratio term over peaks present in both spectra."""
    idx = np.nonzero((u > 0) & (l > 0))[0]
    if idx.size < 2:
        return 0.0, idx.size
    r = (l[idx[1:]] / l[idx[:-1]]) / (u[idx[1:]] / u[idx[:-1]])
    r = np.where(r > 1, 1 / r, r)
    return float(r.mean()), idx.size


def composite(u, l):
    """(match factor, reverse match factor) on the 0-999 scale."""
    fd = _dot(u, l) ** 2
    fr, n_common = _ratio(u, l)
    nu = int((u > 0).sum())
    mf = (nu * fd + n_common * fr) / (nu + n_common) if (nu + n_common) else 0.0
    ur = np.where(l > 0, u, 0)
    rd = _dot(ur, l) ** 2
    nl = int((l > 0).sum())
    rmf = (nl * rd + n_common * fr) / (nl + n_common) if (nl + n_common) else 0.0
    return 999 * mf, 999 * rmf


def search_spectrum(mz, intensity, index: LibraryIndex, ri: float | None = None,
                    ri_system: str | None = "kovats", cfg: MatchConfig | None = None) -> pd.DataFrame:
    cfg = cfg or index.cfg
    if not len(index):
        return pd.DataFrame()
    u = _weighted(mz, intensity, cfg)
    un = u / (np.linalg.norm(u) or 1)
    fast = np.asarray(index.Wn @ un.astype(np.float32)).ravel()
    cand = np.argsort(-fast)[: cfg.prefilter]
    ignore = [m for m in cfg.ignore_mz if 0 <= m <= MZ_MAX]
    rows = []
    for j in cand:
        if fast[j] <= 0.3:
            break
        e = index.entries[j]
        if cfg.mw_check and e.mw and not _mw_consistent(mz, intensity, e.mw):
            continue
        mf, rmf = composite(u, index.weighted(j, ignore))
        dri, pen = np.nan, 0.0
        if cfg.use_ri and ri is not None and np.isfinite(index.ri[j]):
            lri = index.ri[j]
            q = ri
            scale = 1.0
            if index.ri_sys[j] == "fiehn" and ri_system != "fiehn":
                q = np.nan  # different RI systems cannot be compared
            elif index.ri_sys[j] == "fiehn":
                scale = 100.0
            if np.isfinite(q):
                dri = q - lri
                pen = cfg.ri_penalty * max(0.0, abs(dri) / scale - cfg.ri_window)
        in_scope = bool(index.in_scope[j])
        if not in_scope:
            pen += getattr(index.scope, "penalty", 0.0)
        score = max(0.0, 0.7 * mf + 0.3 * rmf - pen)
        rows.append({"name": e.name, "score": round(score, 1), "in_scope": in_scope, "match_factor": round(mf, 1),
                     "reverse_match": round(rmf, 1), "ri_library": None if not np.isfinite(index.ri[j]) else index.ri[j],
                     "delta_ri": None if not np.isfinite(dri) else round(float(dri), 1),
                     "formula": e.formula, "inchikey": e.inchikey, "derivative": e.derivative,
                     "source": e.source, "predicted": "predicted" in e.tags, "lib_index": int(j)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["match_factor"] >= cfg.min_match * 0.8].sort_values("score", ascending=False)
    df = df.assign(_k=df["name"].str.lower().str.strip()).drop_duplicates("_k").drop(columns="_k")
    # probability-like share among the hits (NIST "Prob" analogue)
    if not df.empty:
        z = np.exp((df["score"].to_numpy() - df["score"].max()) / 25.0)
        df["probability"] = np.round(z / z.sum(), 3)
    return df.head(cfg.top_hits).reset_index(drop=True)


def _mw_consistent(mz, intensity, mw) -> bool:
    """False when the query has ions the library compound cannot produce
    (>= 5 % above MW + 2, or >= 20 % above MW): a co-eluting heavier compound
    or a wrong hit."""
    mz = np.asarray(mz, float)
    it = np.asarray(intensity, float)
    if not it.size or it.max() <= 0:
        return True
    rel = it / it.max()
    return not (np.any(rel[mz > mw + 2.5] >= 0.05) or np.any(rel[mz > mw + 0.5] >= 0.20))


def _confidence(row) -> float:
    mf, rmf = row["match_factor"], row["reverse_match"]
    s = 1 / (1 + np.exp(-(0.6 * mf + 0.4 * rmf - 760) / 45))
    d = row.get("delta_ri")
    if d is not None and not pd.isna(d):
        s *= 1.0 if abs(d) <= 10 else 0.85 if abs(d) <= 30 else 0.5
    if row.get("predicted"):
        s *= 0.8
    if row.get("in_scope") is False:
        s *= 0.7
    return float(round(s, 4))


def identify_peaks(peaks, index: LibraryIndex, cfg: MatchConfig | None = None,
                   ri_system: str | None = "kovats") -> pd.DataFrame:
    """Best library hit for every detected peak (plus runner-up names)."""
    cfg = cfg or index.cfg
    rows = []
    for p in peaks:
        hits = search_spectrum(p.mz, p.intensity, index, ri=p.ri, ri_system=ri_system, cfg=cfg)
        base = p.as_dict()
        if hits.empty or hits["match_factor"].iloc[0] < cfg.min_match:
            base.update(name="unknown", score=None, match_factor=None, reverse_match=None, probability=None,
                        delta_ri=None, confidence=0.0, msi_level=4, alternatives="", formula="", source="",
                        lib_index=None, in_scope=None)
        else:
            h = hits.iloc[0]
            conf = _confidence(h)
            ri_ok = h["delta_ri"] is not None and not pd.isna(h["delta_ri"]) and abs(h["delta_ri"]) <= cfg.ri_window
            level = 2 if (h["match_factor"] >= 800 and ri_ok) else 3
            base.update(name=h["name"], score=h["score"], match_factor=h["match_factor"],
                        reverse_match=h["reverse_match"], probability=h["probability"], delta_ri=h["delta_ri"],
                        confidence=conf, msi_level=level, formula=h["formula"], source=h["source"],
                        alternatives="; ".join(f"{n} ({s:.0f})" for n, s in zip(hits["name"].iloc[1:4],
                                                                              hits["score"].iloc[1:4])),
                        lib_index=int(h["lib_index"]), in_scope=bool(h.get("in_scope", True)))
        rows.append(base)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["category"] = np.where(df["confidence"] >= 0.8, "high", np.where(df["confidence"] >= 0.5, "medium", "low"))
    return df
