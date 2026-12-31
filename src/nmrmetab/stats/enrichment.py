"""Pathway over-representation analysis (ORA, as in MetaboAnalyst / MetaboAnalystR
"Pathway analysis"): which KEGG pathways of the chosen organism hold more of
the changed metabolites than expected from the measured ones
(hypergeometric test, Benjamini-Hochberg FDR). Also a rank-based variant
(Mann-Whitney on the per-metabolite statistic) that needs no cut-off.

KEGG data is cached in ``~/.nmrmetab/kegg`` (academic use; see the README)."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from .univariate import p_adjust

_KID = re.compile(r"^C\d{5}$")


def _cache():
    from ..library.online import _cache_dir
    return _cache_dir()


def kegg_pathway_names(refresh: bool = False) -> dict[str, str]:
    """map id (e.g. map00010) -> pathway name."""
    from ..library.online import _get
    f = _cache() / "pathway_names.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    out = {}
    for line in _get("https://rest.kegg.jp/list/pathway").splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            out[k.replace("path:", "")] = v.strip()
    f.write_text(json.dumps(out))
    return out


def kegg_organism_pathways(org: str, refresh: bool = False) -> list[str]:
    """Generic map ids of the pathways KEGG lists for organism ``org``."""
    from ..library.online import _get
    org = org.strip().lower()
    f = _cache() / f"pathways_{org}.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    txt = _get(f"https://rest.kegg.jp/list/pathway/{org}")
    maps = sorted({"map" + re.sub(r"^[a-z]+", "", line.split("\t")[0].replace("path:", ""))
                   for line in txt.splitlines() if "\t" in line})
    if not maps:
        raise ValueError(f"KEGG returned no pathways for organism code '{org}'")
    f.write_text(json.dumps(maps))
    return maps


def pathway_sets(org: str | None = None, min_size: int = 3) -> dict[str, set]:
    """map id -> KEGG compound ids; only metabolic pathways (map00xxx-map01xxx,
    not the global overview maps map011xx/012xx) of ``org`` when given."""
    from ..library.online import kegg_pathway_compounds
    pc = kegg_pathway_compounds()
    keep = set(kegg_organism_pathways(org)) if org and org.lower() not in ("", "none", "any", "all") else None
    out = {}
    for m, cpds in pc.items():
        if not m.startswith("map"):
            continue
        num = int(m[3:])
        if num >= 1100 or (keep is not None and m not in keep):
            continue
        if len(cpds) >= min_size:
            out[m] = set(cpds)
    return out


def _norm(name: str) -> str:
    from ..gcms.scope import name_key
    return name_key(str(name))


def name_to_kegg(names, nmr_library=None) -> dict[str, str]:
    """Map feature names (or KEGG ids) to KEGG compound ids: ids pass through,
    then the NMR library's KEGG cross-references, then the KEGG name list
    (derivatisation suffixes such as ", 3TMS" or "methyl ester" are removed)."""
    out = {}
    lib_idx = {}
    if nmr_library is not None:
        for c in nmr_library:
            kid = (c.kegg or "").split(";")[0].strip()
            if kid:
                for n in [c.name, c.id] + list(getattr(c, "synonyms", []) or []):
                    lib_idx.setdefault(_norm(n), kid)
    kegg_idx = None
    for n in names:
        s = str(n).split(" #")[0].strip()
        if _KID.match(s):
            out[n] = s
            continue
        k = _norm(s)
        if k in lib_idx:
            out[n] = lib_idx[k]
            continue
        if kegg_idx is None:
            try:
                from ..gcms.scope import kegg_name_index
                kegg_idx = kegg_name_index()
            except Exception:
                kegg_idx = {}
        hit = kegg_idx.get(k)
        if hit:
            out[n] = sorted(hit)[0] if isinstance(hit, (set, list, tuple)) else hit
    return out


def ora(hits, background, sets: dict[str, set], names: dict | None = None,
        min_overlap: int = 1) -> pd.DataFrame:
    """Hypergeometric over-representation of ``hits`` (KEGG ids) among the
    ``background`` (all measured KEGG ids) for each pathway set."""
    bg = set(background)
    hits = set(hits) & bg
    N, n = len(bg), len(hits)
    rows = []
    for pid, members in sets.items():
        m = members & bg
        k = len(m & hits)
        if len(m) == 0 or k < min_overlap:
            continue
        p = stats.hypergeom.sf(k - 1, N, len(m), n)
        rows.append({"pathway_id": pid, "pathway": (names or {}).get(pid, pid), "pathway_size": len(members),
                     "measured": len(m), "hits": k, "expected": round(len(m) * n / max(N, 1), 3),
                     "enrichment": round(k / max(len(m) * n / max(N, 1), 1e-12), 3), "p_value": p,
                     "hit_compounds": " ".join(sorted(m & hits))})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["pathway_id", "pathway", "pathway_size", "measured", "hits", "expected",
                                     "enrichment", "p_value", "p_adj", "hit_compounds"])
    df["p_adj"] = p_adjust(df["p_value"].to_numpy(), "fdr_bh")
    return df.sort_values("p_value").reset_index(drop=True)


def rank_enrichment(scores: pd.Series, sets: dict[str, set], names: dict | None = None,
                    min_measured: int = 2) -> pd.DataFrame:
    """Cut-off free test: are the per-compound scores (e.g. -log10 p or |log2FC|,
    indexed by KEGG id) of a pathway's measured compounds higher than those of
    the other measured compounds (one-sided Mann-Whitney)?"""
    s = scores.groupby(level=0).max().dropna()
    rows = []
    for pid, members in sets.items():
        inside = s[s.index.isin(members)]
        if len(inside) < min_measured or len(inside) == len(s):
            continue
        out = s[~s.index.isin(members)]
        p = stats.mannwhitneyu(inside, out, alternative="greater").pvalue
        rows.append({"pathway_id": pid, "pathway": (names or {}).get(pid, pid), "measured": len(inside),
                     "median_score_in": float(inside.median()), "median_score_out": float(out.median()),
                     "p_value": p, "compounds": " ".join(sorted(inside.index))})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_adj"] = p_adjust(df["p_value"].to_numpy(), "fdr_bh")
    return df.sort_values("p_value").reset_index(drop=True)


def enrichment_from_results(result: pd.DataFrame, organism: str | None = None, alpha: float = 0.05,
                            p_col: str = "p_adj", fc: float = 0.0, nmr_library=None,
                            method: str = "ora") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run ORA (or the rank test) from a univariate result table (index = feature
    names, columns p_value/p_adj/log2_fc). Returns (pathways, feature->KEGG map)."""
    names = list(result.index)
    kmap = name_to_kegg(names, nmr_library)
    mapping = pd.DataFrame({"feature": names, "kegg": [kmap.get(n, "") for n in names]})
    if not kmap:
        raise ValueError("None of the features could be matched to a KEGG compound - enrichment needs "
                         "metabolite names (concentration / GC-MS compound tables), not ppm bins.")
    sets = pathway_sets(organism)
    pnames = kegg_pathway_names()
    pcol = p_col if p_col in result else "p_value"
    if method == "rank":
        sc = -np.log10(result[pcol].clip(lower=1e-300).astype(float))
        sc.index = [kmap.get(n) for n in names]
        return rank_enrichment(sc[sc.index.notna()], sets, pnames), mapping
    sig = result[pcol] <= alpha
    if fc > 0 and "log2_fc" in result:
        sig &= result["log2_fc"].abs() >= fc
    hits = {kmap[n] for n in result.index[sig] if n in kmap}
    if not hits:
        raise ValueError(f"No significant metabolite (p ≤ {alpha}) has a KEGG id - nothing to test.")
    return ora(hits, set(kmap.values()), sets, pnames), mapping
