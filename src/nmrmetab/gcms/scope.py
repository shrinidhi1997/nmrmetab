"""Focus GC-MS identification on what can be in the sample.

Many EI spectra look alike (homologous fatty acids, sugar isomers, TMS
artefacts), so a large open library returns plausible-looking but impossible
hits (pesticides in a bacterial extract, drugs in a plant extract). As for
NMR, the library can be scoped by

* **data type** - derivatisation chemistry: TMS (MSTFA/BSTFA, with or without
  methoximation), TBDMS (MTBSTFA), methyl esters (FAMEs) or underivatised;
* **sample type** - a panel of compound classes and named metabolites that
  are routinely reported by GC-MS for that sample type;
* **organism** - compounds of the organism's KEGG metabolic network (the same
  cached KEGG lists as the NMR library).

Each entry is mapped to a parent compound (derivatisation removed from the
name), a compound class and, when possible, a KEGG compound id (by name /
synonym against the KEGG compound list; entries that share an InChIKey
skeleton share the id). In ``prefer`` mode out-of-scope hits are kept but
penalised; in ``restrict`` mode they are not searched at all.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("nmrmetab")

DATA_TYPES = {
    "any": "any derivatisation",
    "tms": "TMS (MSTFA/BSTFA, incl. MeOx-TMS)",
    "tbdms": "TBDMS (MTBSTFA)",
    "fame": "methyl esters (FAMEs, BF3/MeOH)",
    "underivatised": "underivatised (volatiles, extracts)",
}

# ------------------------------------------------------------------ names
_DERIV_WORDS = re.compile(
    r"\b(\d+\s*)?(tms|tbdms|tbs|meox|mox|methoxime|methoxyamine|trimethylsilyl|tert-butyldimethylsilyl|"
    r"o-methyloxime|oxime|derivative|deriv)\b", re.I)
_STEREO = re.compile(r"^(?:\(?[rs+\-]\)?|\([rs](?:,\s*[rs])*\)|l|d|dl|meso|cis|trans|e|z|\(e\)|\(z\))-", re.I)


def parent_name(name: str) -> str:
    """Name of the underivatised parent: 'Glycine, N,N-bis(trimethylsilyl)-, TMS ester' -> 'Glycine',
    'Alanine (2TMS)' -> 'Alanine', 'Hexadecanoic acid, methyl ester' -> 'Hexadecanoic acid'."""
    n = name.strip()
    n = re.sub(r"\s*[\[(][^\])]*(tms|tbdms|meox|mox|derivat|isomer|\bbp\b|major|minor)[^\])]*[\])]", "", n, flags=re.I)
    if "," in n:
        head, tail = n.split(",", 1)
        if re.search(r"trimethylsilyl|tms|tbdms|methyl ester|ethyl ester|oxime|silyl|acetate|derivative", tail, re.I):
            n = head
    m = re.match(r"^methyl\s+(\w[\w\-]*?)oate$", n, re.I)
    if m:
        n = f"{m.group(1)}oic acid"
    n = re.sub(r"\b(mono|di|tri|tetra|penta|hexa|hepta|octa)?(trimethylsilyl|tms)\b.*$", "", n, flags=re.I) or n
    n = _DERIV_WORDS.sub("", n)
    n = re.sub(r"[_\s]+(\d+)$", "", n)          # "Glucose 1" isomer counters
    return re.sub(r"\s{2,}", " ", n).strip(" ,;-") or name


def name_key(name: str) -> str:
    """Normalised key used to compare names across libraries."""
    n = parent_name(name).lower().strip()
    for _ in range(3):
        n2 = _STEREO.sub("", n)
        if n2 == n:
            break
        n = n2
    n = re.sub(r"ic acid$", "ate", n)
    n = re.sub(r"\bacid\b", "", n)
    return re.sub(r"[^a-z0-9]+", "", n)


# ------------------------------------------------------------------ data type
def data_type(e) -> str:
    """Derivatisation chemistry of a library entry: tms | tbdms | fame | underivatised."""
    txt = f"{e.name} {e.derivative} {' '.join(e.synonyms[:3])}"
    if re.search(r"tbdms|tert-butyldimethylsilyl|\btbs\b|mtbstfa", txt, re.I):
        return "tbdms"
    if e.derivative and re.search(r"tms|meox|silyl", e.derivative, re.I):
        return "tms"
    if re.search(r"\btms\b|\d\s*tms|trimethylsilyl|meox|methoxime", txt, re.I):
        return "tms"
    if "Si" in re.findall(r"[A-Z][a-z]?", e.formula or "") and _has_ion(e, 73, 0.3):
        return "tms"
    if re.search(r"methyl ester|^methyl \w+oate$|\bfame\b", e.name, re.I):
        return "fame"
    return "underivatised"


def _has_ion(e, mz, rel):
    if not len(e.mz):
        return False
    k = np.abs(np.asarray(e.mz) - mz) < 0.5
    return bool(k.any() and e.intensity[k].max() >= rel * e.intensity.max())


# ------------------------------------------------------------------ classes
_AA = ("alanine glycine serine threonine valine leucine isoleucine proline glutamine glutamate glutamic aspartate "
       "aspartic asparagine lysine arginine histidine methionine phenylalanine tyrosine tryptophan ornithine "
       "cysteine cystine citrulline homoserine sarcosine norvaline norleucine pyroglutamate pyroglutamic "
       "aminobutyrate aminobutyric diaminopimelate diaminopimelic betaalanine hydroxyproline").split()
CLASS_RULES = {
    "amino acid": lambda k, e: any(a in k for a in _AA) or bool(re.search(r"amino.*(ate|acid)$", k)),
    "fatty acid": lambda k, e: bool(re.search(r"(anoate|enoate|dienoate|trienoate|tetraenoate|palmit|stear|"
                                              r"oleate|linole|myrist|laurate|caprate|caprylate|capro|arachid|"
                                              r"behen|lignocer|cerot|margar|pentadecano|heptadecano)", k)),
    "sterol": lambda k, e: bool(re.search(r"sterol|stanol|cholest|sitost|campest|stigmast|ergost|lanost|"
                                          r"hopan|squalene", k)),
    "sugar": lambda k, e: bool(re.search(r"(ose|ofuranose|opyranose|oside|uronate)$|trehalose|sucrose|maltose|"
                                         r"glucose|fructose|galactose|mannose|ribose|xylose|arabinose|rhamnose|"
                                         r"fucose|sorbose|lactose|raffinose|cellobiose|sedoheptul", k)),
    "sugar alcohol": lambda k, e: bool(re.search(r"(itol|glycerol|inositol|erythritol|threitol)$", k)),
    "organic acid": lambda k, e: _is_small_acid(k, e),
    "phosphate": lambda k, e: "phosph" in k,
    "amine": lambda k, e: bool(re.search(r"amine$|putrescine|cadaverine|spermidine|spermine|ethanolamine|"
                                         r"tyramine|histamine|agmatine", k)),
    "nucleobase": lambda k, e: bool(re.search(r"uracil|thymine|cytosine|adenine|guanine|xanthine|uridine|"
                                              r"adenosine|guanosine|cytidine|inosine|thymidine|uric", k)),
    "phenolic": lambda k, e: bool(re.search(r"phenol|catechol|benzoate|cinnamate|coumar|ferulate|caffeate|"
                                            r"vanill|syring|gallate|hydroxybenz|quinate|shikimate|chlorogen|"
                                            r"flavon|catechin|resveratrol|tyrosol", k)),
    "terpenoid": lambda k, e: bool(re.search(r"pinene|limonene|linalool|myrcene|ocimene|terpine|caryophyll|"
                                             r"humulene|farnesene|geraniol|nerol|citral|camphor|borneol|menthol|"
                                             r"menthone|eucalyptol|cineole|thymol|carvacrol|sabinene|carene|"
                                             r"phellandrene|cadinene|germacrene|bisabol|santal|cedrol|elemene|"
                                             r"copaene|selinene|eugenol|carvone|fenchone|terpinen|cymene|phytol|"
                                             r"nerolidol|ionone|damascen", k))
    or _formula_is(e, {(10, 16), (15, 24), (10, 18), (10, 20), (15, 26), (20, 32)}, o_max=1),
    "hydrocarbon": lambda k, e: bool(e.formula) and set(re.findall(r"[A-Z][a-z]?", e.formula)) == {"C", "H"},
    "indole": lambda k, e: bool(re.fullmatch(r"(\d*(methyl|hydroxy|formyl|acetyl)?)?indole|indole\d*"
                                             r"(acetate|carboxaldehyde|ethanol|lactate|propionate|pyruvate)|"
                                             r"skatole|tryptamine|tryptophol|oxindole|indoxyl\w*", k)),
    "volatile": lambda k, e: (e.mw or 999) < 200 and "Si" not in (e.formula or ""),
}


_ESTER = re.compile(r"\b(methyl|ethyl|propyl|butyl|pentyl|hexyl|octyl|benzyl|phenyl|vinyl|allyl|isopropyl|"
                    r"isobutyl|isoamyl)\s+\w|\bs-\w+|ester|anhydride|\bamide\b|thioate", re.I)


def _is_small_acid(k, e) -> bool:
    """Free carboxylic / keto / hydroxy acids (not esters, not large aryl compounds)."""
    if not re.search(r"ate$", k) or re.search(r"phosphate$|sulfonate$|carbamate$", k):
        return False
    if _ESTER.search(parent_name(e.name)):
        return False
    f = dict((el, int(n) if n else 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", e.formula or ""))
    if f and (f.get("C", 0) > 12 or set(f) - {"C", "H", "O", "N", "Si"}):
        return False
    return True


def _formula_is(e, ch_pairs, o_max=0):
    f = dict((el, int(n) if n else 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", e.formula or ""))
    if not f or set(f) - {"C", "H", "O"} or f.get("O", 0) > o_max:
        return False
    return (f.get("C", 0), f.get("H", 0)) in ch_pairs


def compound_classes(e, key: str | None = None) -> list:
    k = key if key is not None else name_key(e.name)
    return [c for c, rule in CLASS_RULES.items() if rule(k, e)]


# ------------------------------------------------------------------ sample-type panels
_CORE = ["amino acid", "organic acid", "sugar", "sugar alcohol", "phosphate"]
GC_PANELS: dict[str, dict] = {
    "bacterial cells / extract": {
        "classes": _CORE + ["fatty acid", "amine", "nucleobase", "indole"],
        "names": ["trehalose", "glycerol-3-phosphate", "diaminopimelic acid", "N-acetylglucosamine", "putrescine",
                  "cadaverine", "spermidine", "3-hydroxytetradecanoic acid", "cyclopropaneoctanoic acid",
                  "lactic acid", "acetoin", "2,3-butanediol", "indole", "phenylacetic acid", "uracil",
                  "nicotinic acid", "glutathione", "cyclo(Pro-Gly)", "cyclo(Leu-Pro)", "cyclo(Pro-Val)"]},
    "plant extract": {
        "classes": _CORE + ["fatty acid", "sterol", "phenolic", "terpenoid", "amine", "hydrocarbon"],
        "names": ["sucrose", "raffinose", "quinic acid", "shikimic acid", "chlorogenic acid", "phytol",
                  "beta-sitosterol", "stigmasterol", "campesterol", "alpha-tocopherol", "squalene", "GABA"]},
    "plant volatiles / essential oil": {
        "classes": ["terpenoid", "phenolic", "volatile", "hydrocarbon", "fatty acid"],
        "names": ["hexanal", "(E)-2-hexenal", "(Z)-3-hexenol", "benzaldehyde", "methyl salicylate", "nonanal"]},
    "yeast / fungal extract": {
        "classes": _CORE + ["fatty acid", "sterol", "amine", "nucleobase"],
        "names": ["ergosterol", "trehalose", "glycerol", "2-phenylethanol", "isoamyl alcohol", "mannitol",
                  "arabitol", "erythritol"]},
    "serum / plasma": {
        "classes": _CORE + ["fatty acid", "sterol", "nucleobase"],
        "names": ["cholesterol", "urea", "uric acid", "creatinine", "3-hydroxybutyric acid", "alpha-tocopherol"]},
    "urine": {
        "classes": _CORE + ["phenolic", "nucleobase", "amine", "indole"],
        "names": ["urea", "hippuric acid", "creatinine", "pseudouridine", "4-hydroxyphenylacetic acid"]},
    "cerebrospinal fluid": {"classes": _CORE + ["fatty acid"], "names": ["urea", "myo-inositol"]},
    "saliva": {"classes": _CORE + ["fatty acid", "amine"], "names": ["urea", "putrescine", "cadaverine"]},
    "cell culture medium / supernatant": {
        "classes": _CORE + ["fatty acid", "nucleobase"],
        "names": ["pyroglutamic acid", "nicotinamide", "pantothenic acid", "myo-inositol"]},
    "fecal water / gut": {
        "classes": _CORE + ["fatty acid", "phenolic", "indole", "amine", "sterol"],
        "names": ["acetic acid", "propionic acid", "butyric acid", "valeric acid", "isovaleric acid", "skatole",
                  "coprostanol", "cholic acid", "deoxycholic acid"]},
    "tissue extract (liver/muscle/brain)": {
        "classes": _CORE + ["fatty acid", "sterol", "nucleobase", "amine"],
        "names": ["cholesterol", "urea", "creatinine", "taurine", "hypotaurine", "myo-inositol"]},
    "food": {
        "classes": _CORE + ["fatty acid", "sterol", "phenolic", "terpenoid", "volatile"],
        "names": []},
}


def panel_names(sample_type: str) -> list:
    """GC-MS panel names plus the NMR panel for the same sample type (if any)."""
    p = GC_PANELS.get(sample_type, {})
    names = list(p.get("names", []))
    try:
        from ..library.panels import PANELS
        names += PANELS.get(sample_type, [])
    except Exception:  # pragma: no cover
        pass
    return names


# ------------------------------------------------------------------ KEGG mapping
def kegg_name_index(refresh: bool = False) -> dict:
    """name key -> KEGG compound id from the KEGG compound list (cached)."""
    import json

    from ..library.online import _cache_dir, _get
    f = _cache_dir() / "compound_names.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    idx = {}
    txt = _get("https://rest.kegg.jp/list/compound", timeout=180)
    for line in txt.splitlines():
        if "\t" not in line:
            continue
        cid, names = line.split("\t", 1)
        cid = cid.replace("cpd:", "").strip()
        for n in names.split(";"):
            k = name_key(n)
            if k and k not in idx:
                idx[k] = cid
    f.write_text(json.dumps(idx))
    return idx


@dataclass
class EntryInfo:
    parent: str
    key: str
    data_type: str
    classes: list
    kegg: str = ""


def annotate(library, kegg_index: dict | None = None) -> list:
    """EntryInfo for every library entry (cached on the library object)."""
    cache = getattr(library, "_scope_info", None)
    if cache is not None and len(cache) == len(library) and (kegg_index is None or getattr(library, "_scope_kegg", False)):
        return cache
    infos = []
    for e in library:
        par = parent_name(e.name)
        k = name_key(par)
        infos.append(EntryInfo(par, k, data_type(e), compound_classes(e, k)))
    if kegg_index:
        by_skel = {}
        for e, inf in zip(library, infos):
            for n in [e.name] + list(e.synonyms[:15]):
                cid = kegg_index.get(name_key(n))
                if cid:
                    inf.kegg = cid
                    break
            if inf.kegg and e.inchikey:
                by_skel.setdefault(e.inchikey[:14], inf.kegg)
        for e, inf in zip(library, infos):
            if not inf.kegg and e.inchikey and e.inchikey[:14] in by_skel:
                inf.kegg = by_skel[e.inchikey[:14]]
        library._scope_kegg = True
    library._scope_info = infos
    return infos


@dataclass
class LibraryScope:
    data_type: str = "any"                  # any | tms | tbdms | fame | underivatised
    sample_type: str | None = None          # key of GC_PANELS
    organism: str | None = None             # KEGG organism code, e.g. eco
    mode: str = "prefer"                    # prefer | restrict | off
    penalty: float = 60.0                   # score points for an out-of-scope hit in prefer mode
    keep_unmapped: bool = True              # organism filter: keep entries without a KEGG id
    extra_names: tuple = ()                 # always in scope (e.g. internal standards)

    @property
    def active(self) -> bool:
        return self.mode != "off" and (self.data_type != "any" or bool(self.sample_type) or bool(self.organism))

    def describe(self) -> str:
        if not self.active:
            return "whole library"
        parts = []
        if self.data_type != "any":
            parts.append(DATA_TYPES.get(self.data_type, self.data_type))
        if self.sample_type:
            parts.append(self.sample_type)
        if self.organism:
            parts.append(f"KEGG {self.organism}")
        return f"{self.mode}: " + ", ".join(parts)


def scope_mask(library, scope: LibraryScope) -> np.ndarray:
    """Boolean array: True where the entry is in scope."""
    n = len(library)
    if not scope.active:
        return np.ones(n, bool)
    kidx = None
    org_cpds = None
    if scope.organism:
        try:
            from ..library.online import kegg_organism_compounds
            org_cpds = kegg_organism_compounds(scope.organism)
            kidx = kegg_name_index()
        except Exception as exc:
            log.warning("organism filter unavailable (KEGG not reachable and not cached): %s", exc)
    infos = annotate(library, kidx)
    ok = np.ones(n, bool)
    if scope.data_type != "any":
        ok &= np.array([i.data_type == scope.data_type for i in infos])
    if scope.sample_type:
        p = GC_PANELS.get(scope.sample_type, {"classes": [], "names": []})
        names = {name_key(x) for x in panel_names(scope.sample_type)}
        cls = set(p["classes"])
        ok &= np.array([(i.key in names) or bool(cls.intersection(i.classes)) for i in infos])
    if org_cpds is not None:
        ok &= np.array([(i.kegg in org_cpds) if i.kegg else scope.keep_unmapped for i in infos])
    if scope.extra_names:
        extra = {name_key(x) for x in scope.extra_names}
        ok |= np.array([i.key in extra for i in infos])
    return ok


def scope_summary(library, scope: LibraryScope) -> dict:
    m = scope_mask(library, scope)
    infos = annotate(library)
    from collections import Counter
    return {"entries": len(library), "in_scope": int(m.sum()),
            "data_types": dict(Counter(i.data_type for i in infos)),
            "kegg_mapped": int(sum(bool(i.kegg) for i in infos))}
