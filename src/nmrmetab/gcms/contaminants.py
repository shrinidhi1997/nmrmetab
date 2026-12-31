"""Contaminants and artefacts in GC-MS metabolomics, and recovery of small
peaks hidden under them.

Three independent lines of evidence mark a peak as a contaminant:

1. **library hit** - the best hit is a known artefact (derivatisation reagent
   by-products, solvents, plasticisers, column/septum bleed) or a user list;
2. **spectral signature** - cyclic siloxane bleed (m/z 73/207/281/355/429
   dominated), phthalates (m/z 149 base with 167/279), MSTFA by-products;
3. **procedural blank** - the feature is as large in blank runs as in samples
   (sample/blank area ratio below ``blank_ratio``).

Large contaminant peaks also hide small co-eluting metabolites.
:func:`recover_hidden_peaks` models each contaminant as its spectrum times a
robust elution profile, subtracts it from the ion matrix and searches the
residual for peaks that were masked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

CATEGORIES = {
    "derivatisation": "MSTFA/BSTFA/MTBSTFA and methoxyamine by-products, TMS artefacts",
    "solvent": "extraction / injection solvents and their impurities",
    "plasticiser": "phthalates, adipates, antioxidants and slip agents from plastics",
    "bleed": "column and septum bleed (cyclic siloxanes)",
    "blank": "present at similar size in the procedural blank",
    "user": "user-defined contaminant names",
}

PATTERNS = {
    "derivatisation": [
        r"n-methyl-?trifluoroacetamide", r"trifluoroacetamide", r"mstfa", r"bstfa", r"mtbstfa", r"\btmcs\b",
        r"trimethylsilanol", r"silanol, trimethyl", r"hexamethyldisilox", r"hexamethyldisilazane", r"\bhmds\b",
        r"silanamine.*trimethyl", r"bis\(trimethylsilyl\)\s*(amine|ether)$", r"methoxyamine", r"o-methylhydroxylamine",
        r"tert-butyldimethylsilanol", r"silane, .*trimethyl", r"trimethylsilyl (fluoride|chloride|trifluoro)",
        r"n,o-bis\(trimethylsilyl\)", r"trifluoroacetic acid", r"acetamide, 2,2,2-trifluoro",
        r"tetramethylsilane", r"methyl trimethylsilyl", r"silanediol", r"dimethylsilanediol",
        r"ethyl-?trimethylsilane", r"\bdiethylamine\b",
    ],
    "solvent": [
        r"^pyridine$", r"^methanol$", r"^ethanol$", r"^acetonitrile$", r"^chloroform$", r"dichloromethane",
        r"methylene chloride", r"^hexane$", r"^n-hexane$", r"^heptane$", r"^acetone$", r"ethyl acetate",
        r"^toluene$", r"^xylene", r"dimethyl sulfoxide", r"^dmso$", r"^isopropanol$", r"2-propanol$",
        r"^1-butanol$", r"dichlorobenzene", r"tetrahydrofuran", r"diethyl ether", r"^benzene$", r"cyclohexane$",
        r"formamide, n,n-dimethyl", r"n,n-dimethylformamide", r"methyl tert-butyl ether", r"carbon disulfide",
        r"tetrachloroethylene", r"trichloroethylene", r"dimethyl sulfone",
    ],
    "plasticiser": [
        r"phthal", r"benzenedicarboxylic acid", r"adipate", r"hexanedioic acid, bis", r"sebacate",
        r"erucamide", r"13-docosenamide", r"oleamide", r"9-octadecenamide", r"stearamide", r"palmitamide",
        r"irgafos", r"tris\(2,4-di-tert-butylphenyl\) phosph", r"2,4-di-tert-butylphenol",
        r"2,4-bis\(1,1-dimethylethyl\)phenol", r"butylated hydroxytoluene", r"\bbht\b",
        r"2,6-di-tert-butyl-4-methylphenol", r"2,6-bis\(1,1-dimethylethyl\)-4-methyl", r"bisphenol",
        r"nonylphenol", r"octylphenol", r"triphenyl phosph", r"tributyl phosph", r"tris\(2-chloro",
        r"tinuvin", r"benzophenone", r"7,9-di-tert-butyl-1-oxaspiro", r"1-oxaspiro\[4\.5\]deca-6,9-diene",
        r"caprolactam", r"diisooctyl", r"diethylhexyl", r"bis\(2-ethylhexyl\)", r"citrate, tributyl",
        r"acetyl tributyl citrate", r"triacetin",
    ],
    "bleed": [
        r"cyclo(tri|tetra|penta|hexa|hepta|octa|nona|deca)siloxane", r"siloxane", r"silicone",
        r"octamethylcyclotetra", r"decamethylcyclopenta", r"dodecamethylcyclohexa", r"tetradecamethylcyclohepta",
        r"hexadecamethylcycloocta", r"polydimethylsiloxane", r"\bd[3-9]\b siloxane",
    ],
}
_COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in PATTERNS.items()}


def classify_name(name: str, user: list | tuple = ()) -> str | None:
    """Contaminant category of a compound name, or None."""
    if not name or name == "unknown":
        return None
    low = name.lower()
    for u in user:
        if u and u.lower() in low:
            return "user"
    for cat, pats in _COMPILED.items():
        if any(p.search(low) for p in pats):
            return cat
    return None


def classify_spectrum(mz, intensity) -> str | None:
    """Spectral-signature rules for unknown peaks (no reliable library hit needed)."""
    mz = np.round(np.asarray(mz, float)).astype(int)
    it = np.asarray(intensity, float)
    if not it.size or it.max() <= 0:
        return None
    rel = dict(zip(mz, it / it.max()))
    base = int(mz[np.argmax(it)])
    g = rel.get
    # cyclic siloxanes: base peak among the bleed ions and almost nothing else above m/z 100
    bleed_ions = (73, 147, 207, 221, 267, 281, 295, 327, 341, 355, 401, 415, 429)
    if base in (207, 281, 355, 429, 341, 221, 267) and sum(g(k, 0) for k in bleed_ions) > 1.6:
        return "bleed"
    if base == 73 and g(147, 0) > 0.25 and (g(207, 0) > 0.2 or g(281, 0) > 0.2) and g(75, 0) < 0.4:
        return "bleed"
    # phthalates: 149 base peak with 167 / 279 / 205 / 223 companions, few other strong ions
    if base == 149 and (g(167, 0) > 0.1 or g(279, 0) > 0.05 or g(223, 0) > 0.05 or g(205, 0) > 0.05) \
            and g(150, 0) < 0.3:
        return "plasticiser"
    # MSTFA by-product N-methyltrifluoroacetamide (M 127, base 127/58/69)
    if base in (127, 69) and g(127, 0) > 0.5 and g(69, 0) > 0.3 and g(58, 0) > 0.2 and mz.max() < 140:
        return "derivatisation"
    return None


@dataclass
class ContaminantConfig:
    enabled: bool = True
    categories: tuple = ("derivatisation", "solvent", "plasticiser", "bleed", "blank", "user")
    action: str = "flag"               # flag | remove
    user_names: tuple = ()
    blank_group: str = "blank"         # group label of procedural-blank runs
    blank_ratio: float = 3.0           # sample/blank mean area below this -> blank contaminant
    recover: bool = True               # search for small peaks hidden under contaminant peaks
    recover_snr: float = 5.0           # minimum S/N of a recovered peak (on the residual)
    recover_window_s: float = 15.0     # search at most this far either side of a contaminant apex
    min_contaminant_snr: float = 50.0  # only subtract contaminant peaks at least this large
    exclude_mz: list = field(default_factory=list)


def peak_category(row, mz, intensity, cfg: ContaminantConfig) -> str | None:
    """Category for one identified peak (row of the identification table)."""
    if not cfg.enabled:
        return None
    cat = None
    if row is not None:
        name = str(row.get("name", "") or "")
        conf = float(row.get("confidence") or 0)
        if conf >= 0.3:
            cat = classify_name(name, cfg.user_names)
    if cat is None:
        cat = classify_spectrum(mz, intensity)
    return cat if cat in cfg.categories else None


def flag_identifications(idf, peaks, cfg: ContaminantConfig):
    """Add a ``contaminant`` column (category or '') to an identification table."""
    if idf is None or idf.empty:
        return idf
    cats = []
    for k, (_, r) in enumerate(idf.iterrows()):
        p = peaks[k] if k < len(peaks) else None
        cats.append(peak_category(r, p.mz if p is not None else [], p.intensity if p is not None else [], cfg) or "")
    idf = idf.copy()
    idf["contaminant"] = cats
    return idf


def blank_contaminants(table, groups, cfg: ContaminantConfig) -> list:
    """Features whose mean area in samples is < ``blank_ratio`` x the mean area in blank runs."""
    if table is None or groups is None or table.empty:
        return []
    g = groups.reindex(table.index).astype(str).str.lower()
    is_blank = g.str.contains(cfg.blank_group.lower(), regex=False) if cfg.blank_group else g == ""
    if not is_blank.any() or is_blank.all():
        return []
    b = table[is_blank.values].mean()
    s = table[~is_blank.values].mean()
    return [c for c in table.columns if b[c] > 0 and s[c] < cfg.blank_ratio * b[c]]


# ------------------------------------------------------------------ hidden peaks
def subtract_component(M, l, r, i, spectrum, top: int = 8):
    """Remove one component (``spectrum`` over all masses) from the ion matrix in scans l..r.

    The elution profile f(t) is the 30th percentile, over the component's top
    ions, of M[t, ion] / spectrum[ion]: a co-eluting analyte inflates only some
    ion ratios, so a low percentile keeps the subtraction from eating it."""
    s = np.asarray(spectrum, float)
    ions = np.argsort(-s)[:top]
    ions = ions[s[ions] > 0.05 * s.max()]
    if not ions.size:
        return M
    seg = M[l:r + 1][:, ions] / s[ions][None, :]
    f = np.percentile(seg, 30, axis=1)
    f = np.clip(f, 0, None)
    M = M.copy()
    M[l:r + 1] = np.clip(M[l:r + 1] - f[:, None] * s[None, :], 0, None)
    return M
