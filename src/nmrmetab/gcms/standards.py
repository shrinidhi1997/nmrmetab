"""Authentic-standard references for GC-MS: the Supelco 37-component FAME mix
(CRM47885) and any other standard run measured with the user's own method.

``FAME37`` is the certified composition of the mix. ``assign_fame37`` finds the
components in a standard run WITHOUT a spectral library: the saturated esters
form the ladder (m/z 74/87 + molecular ion), the unsaturated ones are searched
at their equivalent chain length (ECL) between them and need their own ions.
``Reference`` stores name, retention time, ECL and measured spectrum; samples
run with the same method are matched on retention AND spectrum (MSI level 1).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .processing import GCPeak, _spec_cos

# lipid, name, carbons, double bonds, ECL on a 5 %-phenyl column (measured on the
# user's ISQ 7610 method, 4-02-26 batch). ``group``: components that share one peak.
_F = [
    ("C4:0", "Methyl butyrate", 4, 0, 4.0), ("C6:0", "Methyl hexanoate", 6, 0, 6.0),
    ("C8:0", "Methyl octanoate", 8, 0, 8.0), ("C10:0", "Methyl decanoate", 10, 0, 10.0),
    ("C11:0", "Methyl undecanoate", 11, 0, 11.0), ("C12:0", "Methyl laurate", 12, 0, 12.0),
    ("C13:0", "Methyl tridecanoate", 13, 0, 13.0),
    ("C14:1", "Methyl myristoleate", 14, 1, 13.88), ("C14:0", "Methyl myristate", 14, 0, 14.0),
    ("C15:1", "Methyl cis-10-pentadecenoate", 15, 1, 14.88), ("C15:0", "Methyl pentadecanoate", 15, 0, 15.0),
    ("C16:1", "Methyl palmitoleate", 16, 1, 15.80), ("C16:0", "Methyl palmitate (hexadecanoate)", 16, 0, 16.0),
    ("C17:1", "Methyl cis-10-heptadecenoate", 17, 1, 16.80), ("C17:0", "Methyl heptadecanoate", 17, 0, 17.0),
    ("C18:3n6", "Methyl gamma-linolenate", 18, 3, 17.53), ("C18:2", "Methyl linoleate / linolelaidate", 18, 2, 17.69),
    ("C18:1c", "Methyl oleate (+ alpha-linolenate)", 18, 1, 17.75), ("C18:1t", "Methyl elaidate / cis-vaccenate", 18, 1, 17.81),
    ("C18:0", "Methyl stearate", 18, 0, 18.0),
    ("C20:4n6", "Methyl arachidonate", 20, 4, 19.35), ("C20:5n3", "Methyl eicosapentaenoate", 20, 5, 19.43),
    ("C20:3n6", "Methyl cis-8,11,14-eicosatrienoate", 20, 3, 19.53),
    ("C20:2", "Methyl cis-11,14-eicosadienoate", 20, 2, 19.71),
    ("C20:1", "Methyl cis-11-eicosenoate (+ C20:3n3)", 20, 1, 19.75),
    ("C20:0", "Methyl arachidate", 20, 0, 20.0), ("C21:0", "Methyl heneicosanoate", 21, 0, 21.0),
    ("C22:6n3", "Methyl docosahexaenoate", 22, 6, 21.27), ("C22:2", "Methyl cis-13,16-docosadienoate", 22, 2, 21.72),
    ("C22:1", "Methyl erucate", 22, 1, 21.75), ("C22:0", "Methyl behenate", 22, 0, 22.0),
    ("C23:0", "Methyl tricosanoate", 23, 0, 23.0), ("C24:1", "Methyl nervonate", 24, 1, 23.77),
    ("C24:0", "Methyl lignocerate", 24, 0, 24.0),
]
FAME37 = pd.DataFrame(_F, columns=["lipid", "name", "carbons", "db", "ecl"])
FAME37["mw"] = 14 * FAME37["carbons"] + 46 - 2 * FAME37["db"]     # methyl ester; C16:0 = 270


def _ions(p: GCPeak) -> dict:
    d = dict(zip(np.round(p.mz).astype(int).tolist(), p.intensity.tolist()))
    b = max(d.values()) if d else 1.0
    return {m: v / b for m, v in d.items()}


def saturated_ladder(peaks: list[GCPeak], carbons=range(6, 31)) -> pd.DataFrame:
    """Saturated straight-chain FAMEs (even and odd): m/z 74 base peak, m/z 87 and
    the chain length from M+ / [M-31]+ / [M-43]+. The heaviest chain whose ions
    form a consistent set wins; the ladder must rise with retention time."""
    cand = []
    for p in peaks:
        d = _ions(p)
        if d.get(74, 0) < 0.7 or d.get(87, 0) < 0.25:
            continue
        # M+ must be (nearly) the heaviest ion: m/z 143, 199, 255 occur in every long
        # FAME and equal [M-43]+ of shorter ones, so fragments alone cannot decide.
        total = sum(d.values())
        with_m, without = [], []
        for n in carbons:
            mw = 14 * n + 46
            m, m31, m43 = d.get(mw, 0), d.get(mw - 31, 0), d.get(mw - 43, 0)
            above = sum(v for k, v in d.items() if k > mw + 2) / total
            if m >= 0.003 and max(m31, m43) >= 0.003 and above <= 0.02:
                with_m.append(n)
            elif above <= 0.01 and ((m31 >= 0.003 and m43 >= 0.003) or (n <= 8 and m31 >= 0.02)):
                without.append(n)
        best = max(with_m) if with_m else min(without) if without else None
        if best:
            cand.append((best, p))
    # strongest peak per chain length, then longest increasing ladder
    by = {}
    for n, p in cand:
        if n not in by or p.height > by[n].height:
            by[n] = p
    items = sorted(by.items(), key=lambda t: t[1].rt)
    if not items:
        return pd.DataFrame(columns=["carbon", "rt_s", "peak"])
    L = [1] * len(items); prev = [-1] * len(items)
    for i in range(len(items)):
        for j in range(i):
            if items[j][0] < items[i][0] and L[j] + 1 > L[i]:
                L[i], prev[i] = L[j] + 1, j
    i = int(np.argmax(L)); chain = []
    while i >= 0:
        chain.append(items[i]); i = prev[i]
    chain.reverse()
    return pd.DataFrame({"carbon": [n for n, _ in chain], "rt_s": [p.rt for _, p in chain],
                         "peak": [p for _, p in chain]})


def _ecl_to_rt(lad: pd.DataFrame, ecl):
    return np.interp(ecl, lad["carbon"].to_numpy(float), lad["rt_s"].to_numpy(float), left=np.nan, right=np.nan)


def assign_fame37(peaks: list[GCPeak], tol_s: float = 4.0) -> pd.DataFrame:
    """Assign the components of the 37-FAME mix to the peaks of a standard run.
    Columns: lipid, name, mw, ecl, rt_expected_s, rt_s, peak (GCPeak or None)."""
    lad = saturated_ladder(peaks)
    out = FAME37.copy()
    out["rt_expected_s"], out["rt_s"], out["peak"] = np.nan, np.nan, None
    if len(lad) < 4:
        return out
    exact = dict(zip(lad["carbon"], lad["peak"]))
    out["rt_expected_s"] = _ecl_to_rt(lad, out["ecl"].to_numpy(float))
    used = {id(p) for p in exact.values()}
    for i, r in out.iterrows():
        if r["db"] == 0 and r["carbons"] in exact:
            out.at[i, "rt_s"], out.at[i, "peak"] = exact[r["carbons"]].rt, exact[r["carbons"]]
    # unsaturated esters: all at once (a greedy choice shifts a whole cluster by one peak)
    un = [i for i, r in out.iterrows() if r["db"] and np.isfinite(r["rt_expected_s"])]
    alk = []
    for q in peaks:
        d = _ions(q)
        if id(q) not in used and d.get(55, 0) + d.get(67, 0) + d.get(79, 0) >= 0.6:
            alk.append((q, d))
    if un and alk:
        from scipy.optimize import linear_sum_assignment
        big = 1e3
        cost = np.full((len(un), len(alk)), big)
        for a, i in enumerate(un):
            mw, t0 = int(out.at[i, "mw"]), out.at[i, "rt_expected_s"]
            for b, (q, d) in enumerate(alk):
                dt = abs(q.rt - t0)
                if dt <= tol_s:
                    seen = max(d.get(mw - k, 0) for k in (0, 31, 32, 74))
                    cost[a, b] = dt + (0 if seen >= 0.005 else 2.0)
        for a, b in zip(*linear_sum_assignment(cost)):
            if cost[a, b] < big:
                out.at[un[a], "rt_s"], out.at[un[a], "peak"] = alk[b][0].rt, alk[b][0]
    return out


@dataclass
class Reference:
    """Compounds measured as authentic standards with one GC method."""
    name: str = "reference"
    entries: list = field(default_factory=list)   # dicts: name, rt_s, mz, intensity, mw, lipid

    def __len__(self):
        return len(self.entries)

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"format": "nmrmetab-gcms-reference", "version": 1, "name": self.name,
                                 "entries": self.entries}), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path) -> "Reference":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != "nmrmetab-gcms-reference":
            raise ValueError(f"{Path(path).name} is not an nmrmetab GC-MS reference file")
        return cls(d.get("name", Path(path).stem), d["entries"])

    @classmethod
    def from_fame37(cls, peaks: list[GCPeak], name: str = "Supelco 37 FAME mix") -> "Reference":
        ent = []
        for r in assign_fame37(peaks).itertuples():
            if r.peak is not None:
                ent.append({"name": r.name, "lipid": r.lipid, "mw": int(r.mw), "rt_s": round(r.peak.rt, 2),
                            "mz": np.round(r.peak.mz, 1).tolist(),
                            "intensity": np.round(999 * r.peak.intensity / r.peak.intensity.max(), 1).tolist()})
        if len(ent) < 4:
            raise ValueError("fewer than 4 components of the 37-FAME mix were found in this run "
                             "(m/z 74/87 series with molecular ions)")
        return cls(name, ent)


def apply_reference(ident: pd.DataFrame, peaks: list[GCPeak], ref: Reference | None, rt_tol_s: float = 5.0,
                    min_similarity: float = 0.75, close_s: float = 1.5,
                    close_similarity: float = 0.6) -> pd.DataFrame:
    """Name peaks that agree with an authentic standard in retention time (within
    ``rt_tol_s``) and spectrum; within ``close_s`` a weak, noisy spectrum may
    agree less (``close_similarity``). Best pairs first, one peak per standard. The
    library name is kept in ``alternatives``; MSI level becomes 1."""
    if ref is None or not len(ref) or ident is None or ident.empty:
        return ident
    pairs = []
    for i, p in enumerate(peaks):
        for j, e in enumerate(ref.entries):
            dt = abs(p.rt - e["rt_s"])
            if dt <= rt_tol_s:
                sim = _spec_cos(p.mz, p.intensity, e["mz"], e["intensity"])
                if sim >= (close_similarity if dt <= close_s else min_similarity):
                    pairs.append((sim - 0.1 * dt / rt_tol_s, sim, dt, i, j))
    ident = ident.copy()
    for col, v in (("reference_similarity", np.nan), ("reference_drt_s", np.nan)):
        ident[col] = v
    for col, v in (("msi_level", 4), ("category", "low"), ("source", "")):
        if col not in ident:
            ident[col] = v
    ident["alternatives"] = ident.get("alternatives", pd.Series("", index=ident.index)).astype(object)
    ident["name"] = ident["name"].astype(object)
    done_i, done_j = set(), set()
    for _, sim, dt, i, j in sorted(pairs, key=lambda t: -t[0]):
        if i in done_i or j in done_j:
            continue
        done_i.add(i); done_j.add(j)
        ix = ident.index[i]
        old = str(ident.at[ix, "name"])
        if old not in ("unknown", ref.entries[j]["name"]):
            alt = str(ident.at[ix, "alternatives"] or "")
            ident.at[ix, "alternatives"] = f"library: {old}" + (f"; {alt}" if alt and alt != "nan" else "")
        ident.at[ix, "name"] = ref.entries[j]["name"]
        ident.at[ix, "confidence"] = round(min(0.99, 0.5 + 0.5 * sim), 4)
        ident.at[ix, "msi_level"] = 1
        ident.at[ix, "category"] = "standard"
        ident.at[ix, "source"] = f"standard: {ref.name}"
        ident.at[ix, "reference_similarity"] = round(sim, 3)
        ident.at[ix, "reference_drt_s"] = round(dt, 2)
    return check_alkanes(ident, ref)


def check_alkanes(ident: pd.DataFrame, ref: Reference, tolerance: float = 0.18) -> pd.DataFrame:
    """EI spectra of alkanes hardly show the chain length, so C6 and C16 alkanes get the
    same score. On a non-polar column an alkane elutes with the FAME of about the same
    mass; alkane names that contradict the ladder of the standard become
    'alkane, about C<n>' (MSI level 3), n from the retention time."""
    lad = sorted((e["rt_s"], e["mw"]) for e in ref.entries if str(e.get("lipid", "")).endswith(":0") and e.get("mw"))
    if len(lad) < 4 or "formula" not in ident:
        return ident
    t, mw = np.array(lad, float).T
    for ix, r in ident.iterrows():
        m = re.fullmatch(r"C(\d+)H(\d+)", str(r["formula"] or ""))
        rt = float(r["rt_min"]) * 60
        if not m or int(m[2]) != 2 * int(m[1]) + 2 or r["msi_level"] == 1 or not t[0] <= rt <= t[-1]:
            continue
        here = float(np.interp(rt, t, mw))
        if abs((14 * int(m[1]) + 2) / here - 1) > tolerance:
            alt = str(r["alternatives"] or "")
            ident.at[ix, "alternatives"] = f"library: {r['name']}" + (f"; {alt}" if alt and alt != "nan" else "")
            ident.at[ix, "name"] = f"alkane, about C{round((here - 2) / 14)}"
            ident.at[ix, "msi_level"] = 3
    return ident


# ------------------------------------------------------------------ scoring library names against the truth
_ACID = {4: "butyr|butan", 6: "caproate|hexano", 8: "capryl|octano", 10: "caprate|capric|decano", 11: "undecano",
         12: "laur|dodecano", 13: "tridecano", 14: "myrist|tetradec", 15: "pentadec", 16: "palmit|hexadec",
         17: "margar|heptadec", 18: "stear|octadec|ole|elaid|linol", 20: "arachi|eicos|icos", 21: "heneicos|henicos",
         22: "behen|docos|eruc|brass", 23: "tricos", 24: "lignocer|tetracos|nervon"}
_BRANCHED = re.compile(r"\d-methyl|dimethyl|trimethyl|ethylhex|cyclo|hydroxy|oxo|epoxy|iso|butyl|hexyl|phenyl", re.I)


def fame_name_matches(name: str, carbons: int, db: int) -> bool:
    """True when a library name is the straight-chain methyl ester with this chain
    length and number of double bonds (EI spectra cannot give bond positions)."""
    n = str(name).lower()
    m = re.fullmatch(r"c(\d+) fame.*", n)
    if m:
        return int(m.group(1)) == carbons and db == 0
    if "methyl" not in n or _BRANCHED.search(n.replace("methyl ester", "")):
        return False
    if not re.search(_ACID[carbons], n):
        return False
    if carbons == 10 and re.search("undec|dodec|tridec|tetradec|pentadec|hexadec|heptadec|octadec", n):
        return False
    if carbons in (6, 8, 10) and re.search("deca|cosan", n) and carbons != 10:
        return False
    k = 6 if "hexaen" in n else 5 if "pentaen" in n else 4 if re.search("tetraen|arachidonate", n) else \
        3 if re.search("trien|linolen", n) else 2 if re.search("dien|linole|linolel", n) else \
        1 if re.search("[a-z]enoate|[a-z]enoic|palmitole|myristole|oleate|oleic|elaid|eruc|nervon", n) else 0
    return k == db
