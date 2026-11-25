"""Build the reference library from public BMRB metabolomics entries (NMR-STAR
JSON as served by ``https://api.bmrb.io/v2/entry/<id>``).

For every entry we derive, from the assigned chemical shifts + covalent bond
table:

* proton clusters with exact proton counts (equivalent / diastereotopic H
  handled through the parent heavy atom)
* attached-carbon shifts -> HSQC peaks, CH/CH2/CH3 type
* COSY (2/3-bond) and TOCSY (spin-system) cluster pairs
* pH sensitivity flags (H near N or carboxylate) -> wider shift tolerance
* the real multiplet line pattern from BMRB's experimental 1H transition
  list; first-order binomial simulation from topology when missing

BMRB data are freely available; please cite Ulrich et al., Nucleic Acids
Res. 2008 (BioMagResBank) when publishing results that use this library.
"""
from __future__ import annotations

import json
import logging
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .model import Cluster, Compound, Library, binomial_lines, multiplet_from_lines

log = logging.getLogger("nmrmetab.library")

BMRB_API = "https://api.bmrb.io/v2/entry/{}"


def fetch_entry(entry_id: str, cache_dir: str | Path | None = None, timeout: float = 30) -> dict:
    """Download one BMRB entry (cached on disk if ``cache_dir`` given)."""
    if cache_dir:
        p = Path(cache_dir) / f"{entry_id}.json"
        if p.exists():
            return json.loads(p.read_text())
    req = urllib.request.Request(BMRB_API.format(entry_id), headers={"User-Agent": "nmrmetab"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / f"{entry_id}.json").write_text(json.dumps(data))
    return data


def _tags(sf) -> dict:
    return {t[0]: t[1] for t in sf.get("tags", [])}


def _loop(sf, cat):
    for lp in sf.get("loops", []):
        if lp["category"] == cat:
            return [dict(zip(lp["tags"], row)) for row in lp["data"]]
    return []


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _parse_core(entry: dict, ecoli_ids: set | None = None) -> Compound | None:
    if len(entry) == 1 and "saveframes" not in entry:
        entry = next(iter(entry.values()))
    eid = entry.get("entry_id")
    sfs = entry.get("saveframes", [])
    by_cat = defaultdict(list)
    for sf in sfs:
        by_cat[sf["category"]].append(sf)
    if not by_cat.get("chem_comp"):
        return None
    if not by_cat.get("assigned_chemical_shifts"):
        return _from_peak_list(eid, by_cat, ecoli_ids)
    cc = by_cat["chem_comp"][0]
    cct = _tags(cc)
    title = _tags(by_cat["entry_information"][0]).get("Title", eid) if by_cat.get("entry_information") else eid
    name = cct.get("Name") if cct.get("Name") not in (None, ".", "?") else title
    # identifiers
    links = _loop(cc, "_Chem_comp_db_link")
    ids = {"kegg": "", "pubchem": "", "chebi": "", "hmdb": ""}
    for l in links:
        db = (l.get("Database_code") or "").lower()
        acc = l.get("Accession_code") or ""
        if "kegg" in db:
            ids["kegg"] = acc
        elif "pubchem" in db and not ids["pubchem"]:
            ids["pubchem"] = acc
        elif "chebi" in db:
            ids["chebi"] = acc
        elif "hmdb" in db:
            ids["hmdb"] = acc
    smiles = ""
    for r in _loop(cc, "_Chem_comp_SMILES"):
        smiles = r.get("String", "") or smiles
        if r.get("Type") == "canonical":
            break
    # topology
    atoms = {r["Atom_ID"]: r["Type_symbol"] for r in _loop(cc, "_Chem_comp_atom")}
    nbr = defaultdict(set)
    for b in _loop(cc, "_Chem_comp_bond"):
        a1, a2 = b.get("Atom_ID_1"), b.get("Atom_ID_2")
        if a1 and a2:
            nbr[a1].add(a2)
            nbr[a2].add(a1)
    # shifts
    shifts = defaultdict(set)  # atom -> set of values
    for sf in by_cat["assigned_chemical_shifts"][:1]:
        for r in _loop(sf, "_Atom_chem_shift"):
            v = _num(r.get("Val"))
            if v is not None:
                shifts[r["Atom_ID"]].add(round(v, 4))
    if not shifts:
        return None
    # field / pH
    field_mhz = 500.0
    for sf in by_cat.get("NMR_spectrometer", []):
        f = _num(_tags(sf).get("Field_strength"))
        if f:
            field_mhz = f
            break
    ph = None
    for sf in by_cat.get("sample_conditions", []):
        for r in _loop(sf, "_Sample_condition_variable"):
            if (r.get("Type") or "").lower() == "ph":
                ph = _num(r.get("Val"))
    # group protons by parent heavy atom
    parent_of = {}
    for a, t in atoms.items():
        if t == "H":
            heavy = [n for n in nbr[a] if atoms.get(n) != "H"]
            parent_of[a] = heavy[0] if heavy else None
    groups = defaultdict(list)
    for h, p in parent_of.items():
        groups[p].append(h)
    clusters_raw = []  # (ppm, nH, atoms, parent)
    for p, hs in groups.items():
        vals = set()
        for h in hs:
            vals |= shifts.get(h, set())
        if not vals:
            continue
        vals = sorted(vals)
        # merge near-identical values
        merged = []
        for v in vals:
            if merged and abs(v - merged[-1][-1]) < 0.002:
                merged[-1].append(v)
            else:
                merged.append([v])
        k = len(merged)
        for grp in merged:
            clusters_raw.append((float(np.mean(grp)), len(hs) / k, hs, p))
    if not clusters_raw:
        return None
    # merge clusters of different parents with identical shift (e.g. symmetric molecules)
    clusters_raw.sort(key=lambda x: -x[0])
    clusters: list[Cluster] = []
    parents: list[list] = []
    for ppm, nh, hs, p in clusters_raw:
        ptype = atoms.get(p, "")
        exch = ptype in ("O", "N", "S")
        c_ppm = None
        if ptype == "C" and shifts.get(p):
            c_ppm = float(np.mean(sorted(shifts[p])))
        n_h_on_parent = sum(1 for n in nbr[p] if atoms.get(n) == "H") if p else 0
        ch_type = {1: "CH", 2: "CH2", 3: "CH3"}.get(n_h_on_parent) if ptype == "C" else None
        # pH sensitivity: parent bonded to N, or to a carboxyl / phosphate group
        ph_sens = False
        if p:
            for n in nbr[p]:
                if atoms.get(n) == "N":
                    ph_sens = True
                if atoms.get(n) == "C":
                    o_count = sum(1 for m in nbr[n] if atoms.get(m) == "O")
                    if o_count >= 2:
                        ph_sens = True
                if atoms.get(n) == "O" and any(atoms.get(m) == "P" for m in nbr[n]):
                    ph_sens = True
        # sp2 C-H next to ring nitrogen (imidazole, purine, pyridine): strongly pH dependent
        ring_n = (ptype == "C" and len(nbr[p]) == 3
                  and any(atoms.get(n) == "N" for n in nbr[p]))
        if ring_n:
            ph_sens = True  # e.g. imidazole ring CH (strongly pH dependent)
        if clusters and abs(clusters[-1].ppm - ppm) < 0.002 and clusters[-1].exch == exch \
                and (clusters[-1].c_ppm is None or c_ppm is None or abs(clusters[-1].c_ppm - c_ppm) < 0.5):
            clusters[-1].nH += nh
            clusters[-1].atoms += list(hs)
            parents[-1].append(p)
            continue
        clusters.append(Cluster(ppm=round(ppm, 4), nH=float(nh), atoms=list(hs), exch=exch,
                                c_ppm=c_ppm, ch_type=ch_type,
                                tol=(0.12 if ring_n else 0.05) if ph_sens else 0.03,
                                ph_sensitive=ph_sens))
        parents.append([p])
    # COSY / TOCSY from topology
    h_to_cluster = {}
    for i, c in enumerate(clusters):
        for h in c.atoms:
            h_to_cluster.setdefault(h, set()).add(i)
    cosy = set()
    for i, c in enumerate(clusters):
        if c.exch:
            continue
        for p in parents[i]:
            if not p:
                continue
            # geminal (2-bond) and vicinal (3-bond) partners
            partners = set()
            for h in nbr[p]:
                if atoms.get(h) == "H":
                    partners |= h_to_cluster.get(h, set())
            for n in nbr[p]:
                if atoms.get(n) == "H":
                    continue
                for h in nbr[n]:
                    if atoms.get(h) == "H":
                        partners |= h_to_cluster.get(h, set())
            for j in partners:
                if j != i and not clusters[j].exch:
                    cosy.add(tuple(sorted((i, j))))
    # TOCSY = connected components of the COSY graph
    adj = defaultdict(set)
    for i, j in cosy:
        adj[i].add(j)
        adj[j].add(i)
    comp_of = {}
    for i in range(len(clusters)):
        if i in comp_of:
            continue
        stack, cid = [i], i
        while stack:
            k = stack.pop()
            if k in comp_of:
                continue
            comp_of[k] = cid
            stack.extend(adj[k] - set(comp_of))
    tocsy = sorted({tuple(sorted((i, j))) for i in comp_of for j in comp_of
                    if i < j and comp_of[i] == comp_of[j] and not clusters[i].exch
                    and not clusters[j].exch})
    # multiplet lines from the experimental transition list
    _attach_lines(clusters, by_cat.get("spectral_peak_list", []), field_mhz)
    # simulated fallback for clusters without lines
    for i, c in enumerate(clusters):
        if c.lines == [[0.0, 1.0]] and c.mult == "s" and not c.exch:
            nn = 0
            for p in parents[i]:
                if not p:
                    continue
                for n in nbr[p]:
                    if atoms.get(n) == "C":
                        for h in nbr[n]:
                            if atoms.get(h) == "H" and not (h_to_cluster.get(h, set()) & {i}):
                                nn += 1
            if nn:
                c.lines = binomial_lines(nn, 7.0)
                c.mult = multiplet_from_lines(c.lines) + "*"  # * = simulated
    c13 = sorted([[a, float(np.mean(sorted(v)))] for a, v in shifts.items() if atoms.get(a) == "C"],
                 key=lambda x: -x[1])
    comp = Compound(
        id=eid, name=str(name).replace("_", " ").strip(), clusters=clusters,
        formula=str(cct.get("Formula", "")).replace(" ", ""),
        mw=_num(cct.get("Formula_weight")), inchi=str(cct.get("InChI_code", "") or ""),
        smiles=smiles, field_mhz=field_mhz, ph=ph, c13=c13,
        cosy=[list(x) for x in sorted(cosy)], tocsy=[list(x) for x in tocsy],
        ecoli=bool(ecoli_ids and eid in ecoli_ids), **ids)
    return comp


_DSS_LINES = (0.0, 0.63, 1.76, 2.91)


def _best_1h_lines(peak_lists: list) -> list[tuple[float, float]]:
    """Return (ppm, intensity) lines of the most informative 1D 1H list."""
    best = None
    for sf in peak_lists:
        dims = _loop(sf, "_Spectral_dim")
        if len(dims) != 1 or dims[0].get("Atom_type") != "H":
            continue
        lines = []
        trans = _loop(sf, "_Spectral_transition_char")
        tint = {r["Spectral_transition_ID"]: _num(r.get("Intensity_val"))
                for r in _loop(sf, "_Spectral_transition_general_char")}
        for r in trans:
            v, it = _num(r.get("Chem_shift_val")), tint.get(r.get("Spectral_transition_ID"))
            if v is not None and it:
                lines.append((v, it))
        if not lines:  # fall back to peak list
            pint = {r["Peak_ID"]: _num(r.get("Intensity_val"))
                    for r in _loop(sf, "_Peak_general_char")}
            for r in _loop(sf, "_Peak_char"):
                v, it = _num(r.get("Chem_shift_val")), pint.get(r.get("Peak_ID"))
                if v is not None and it:
                    lines.append((v, it))
        if not lines:
            continue
        name = _tags(sf).get("Experiment_name", "")
        score = len(lines) + (1000 if name.strip() == "1D 1H" else 0)
        if best is None or score > best[0]:
            best = (score, lines)
    return best[1] if best else []


def _from_peak_list(eid, by_cat, ecoli_ids) -> Compound | None:
    """Entries without assignments: multiplets from the 1H peak list, proton
    counts distributed by multiplet intensity over the C-H proton count."""
    cc = by_cat["chem_comp"][0]
    cct = _tags(cc)
    lines = _best_1h_lines(by_cat.get("spectral_peak_list", []))
    if not lines:
        return None
    field_mhz = 500.0
    for sf in by_cat.get("NMR_spectrometer", []):
        f = _num(_tags(sf).get("Field_strength"))
        if f:
            field_mhz = f
            break
    mx = max(it for _, it in lines)
    clean = []
    for v, it in lines:
        if abs(v) < 0.04 or 4.70 <= v <= 4.86:
            continue
        if any(abs(v - d) < 0.02 for d in _DSS_LINES[1:]) and it < 0.15 * mx:
            continue
        clean.append((v, it))
    if not clean:
        return None
    clean.sort(reverse=True)
    groups = [[clean[0]]]
    for v, it in clean[1:]:
        if (groups[-1][-1][0] - v) * field_mhz <= 18.0:
            groups[-1].append((v, it))
        else:
            groups.append([(v, it)])
    # proton count: H bonded to carbon (bond table) or formula H count
    atoms_bonds = _loop(cc, "_Chem_comp_bond")
    n_ch = 0
    for b in atoms_bonds:
        a1, a2 = b.get("Atom_ID_1", ""), b.get("Atom_ID_2", "")
        if (a1.startswith("C") and a2.startswith("H")) or (a2.startswith("C") and a1.startswith("H")):
            n_ch += 1
    if not n_ch:
        import re
        m = re.search(r"H\s*(\d+)", str(cct.get("Formula", "")))
        n_ch = int(m.group(1)) if m else len(groups)
    areas = np.array([sum(it for _, it in g) for g in groups], float)
    raw = areas / areas.sum() * n_ch
    nh = np.maximum(np.round(raw * 2) / 2, 0.5)
    clusters = []
    for g, n in zip(groups, nh):
        tot = sum(it for _, it in g)
        centre = sum(v * it for v, it in g) / tot
        ls = [[round((v - centre) * field_mhz, 3), round(it / tot, 4)] for v, it in g]
        clusters.append(Cluster(ppm=round(centre, 4), nH=float(n), lines=ls,
                                mult=multiplet_from_lines(ls), tol=0.04))
    title = _tags(by_cat["entry_information"][0]).get("Title", eid) if by_cat.get("entry_information") else eid
    name = cct.get("Name") if cct.get("Name") not in (None, ".", "?") else title
    return Compound(id=eid, name=str(name).replace("_", " ").strip(), clusters=clusters,
                    formula=str(cct.get("Formula", "")).replace(" ", ""),
                    mw=_num(cct.get("Formula_weight")), inchi=str(cct.get("InChI_code", "") or ""),
                    field_mhz=field_mhz, ecoli=bool(ecoli_ids and eid in ecoli_ids),
                    tags=["nH-estimated", "peak-list-only"])


def _attach_lines(clusters: list[Cluster], peak_lists: list, field_mhz: float):
    """Assign BMRB 1H transitions (lines) to the nearest cluster."""
    best = None
    for sf in peak_lists:
        dims = _loop(sf, "_Spectral_dim")
        if len(dims) != 1 or dims[0].get("Atom_type") != "H":
            continue
        trans = _loop(sf, "_Spectral_transition_char")
        ints = {r["Spectral_transition_ID"]: _num(r.get("Intensity_val"))
                for r in _loop(sf, "_Spectral_transition_general_char")}
        lines = []
        for r in trans:
            v = _num(r.get("Chem_shift_val"))
            it = ints.get(r.get("Spectral_transition_ID"))
            if v is not None and it is not None and it > 0:
                lines.append((v, it))
        if not lines:
            continue
        name = _tags(sf).get("Experiment_name", "")
        score = len(lines) + (1000 if name.strip() == "1D 1H" else 0)
        if best is None or score > best[0]:
            best = (score, lines)
    if best is None:
        return
    lines = best[1]
    vis = [i for i, c in enumerate(clusters) if not c.exch]
    if not vis:
        return
    centers = np.array([clusters[i].ppm for i in vis])
    max_dev = max(0.03, 30.0 / field_mhz)
    assigned = defaultdict(list)
    for v, it in lines:
        d = np.abs(centers - v)
        k = int(np.argmin(d))
        if d[k] <= max_dev:
            assigned[vis[k]].append((v, it))
    for i, ls in assigned.items():
        c = clusters[i]
        ls = sorted(ls, reverse=True)
        tot = sum(it for _, it in ls)
        if tot <= 0:
            continue
        # drop weak satellite lines (13C satellites / impurities) < 3% of the multiplet
        ls = [(v, it) for v, it in ls if it / tot >= 0.03]
        tot = sum(it for _, it in ls)
        centroid = sum(v * it for v, it in ls) / tot
        # use centroid only if consistent with the assignment (avoids mis-assigned lines)
        if abs(centroid - c.ppm) < 0.02:
            c.ppm = round(centroid, 4)
        c.lines = [[round((v - c.ppm) * field_mhz, 3), round(it / tot, 4)] for v, it in ls]
        c.mult = multiplet_from_lines(c.lines)


AQUEOUS = ("D2O", "H2O", "WATER", "BUFFER", "PHOSPHATE")


def _solvent(by_cat) -> str:
    """Entry solvent from the sample components (aqueous preferred if any)."""
    found = []
    for sf in by_cat.get("sample", []):
        for r in _loop(sf, "_Sample_component"):
            if (r.get("Type") or "").lower() == "solvent":
                found.append((r.get("Mol_common_name") or "").strip())
    if not found:
        return "D2O"
    for f in found:
        if any(a in f.upper() for a in AQUEOUS):
            return "D2O" if "D2O" in f.upper() else "H2O"
    f = found[0].upper()
    if "DMSO" in f:
        return "DMSO"
    if "CDCL3" in f or "CHLOROFORM" in f:
        return "CDCl3"
    if "MEOD" in f or "METHANOL" in f or "CD3OD" in f:
        return "CD3OD"
    return found[0] or "unknown"


def _hsqc_peaks(by_cat) -> list:
    """Experimental [1H,13C] HSQC peak list(s) of an entry."""
    out = []
    for sf in by_cat.get("spectral_peak_list", []):
        dims = _loop(sf, "_Spectral_dim")
        types = {d.get("ID"): d.get("Atom_type") for d in dims}
        if sorted(types.values()) != ["C", "H"]:
            continue
        name = (_tags(sf).get("Experiment_name") or "").upper()
        if "HMBC" in name or "TOCSY" in name or "COSY" in name:
            continue
        peaks = defaultdict(dict)
        for r in _loop(sf, "_Peak_char"):
            v = _num(r.get("Chem_shift_val"))
            if v is not None:
                peaks[r.get("Peak_ID")][types.get(r.get("Spectral_dim_ID"))] = v
        for p in peaks.values():
            if "H" in p and "C" in p and 0 <= p["H"] <= 12 and 0 <= p["C"] <= 220:
                out.append([round(p["H"], 4), round(p["C"], 3)])
    seen, uniq = set(), []
    for h, c in out:
        k = (round(h, 2), round(c, 1))
        if k not in seen:
            seen.add(k)
            uniq.append([h, c])
    return uniq


def _from_annotated_peaks(eid, by_cat, ecoli_ids) -> Compound | None:
    """Peak lists whose peaks carry 'mult_nH' details (e.g. s_2H, m_1H), as in
    the BMRB fragment-library entries; solvent peaks are skipped."""
    import re
    cc = by_cat["chem_comp"][0]
    cct = _tags(cc)
    pat = re.compile(r"^([a-z]+)_(\d+(?:\.\d+)?)H$")
    for sf in by_cat.get("spectral_peak_list", []):
        dims = _loop(sf, "_Spectral_dim")
        if len(dims) != 1 or dims[0].get("Atom_type") != "H":
            continue
        pk = _loop(sf, "_Peak_char")
        if not pk or not any(pat.match((r.get("Details") or "").strip()) for r in pk):
            continue
        trans = [_num(r.get("Chem_shift_val")) for r in _loop(sf, "_Spectral_transition_char")]
        trans = [t for t in trans if t is not None]
        field_mhz = 500.0
        for s2 in by_cat.get("NMR_spectrometer", []):
            f = _num(_tags(s2).get("Field_strength"))
            if f:
                field_mhz = f
                break
        clusters = []
        for r in pk:
            mm = pat.match((r.get("Details") or "").strip())
            v = _num(r.get("Chem_shift_val"))
            if not mm or v is None:
                continue
            mult, nh = mm.group(1), float(mm.group(2))
            near = [t for t in trans if abs(t - v) * field_mhz <= 25]
            if near and mult != "s":
                lines = [[round((t - v) * field_mhz, 3), round(1 / len(near), 4)] for t in near]
            else:
                lines = [[0.0, 1.0]]
            clusters.append(Cluster(ppm=round(v, 4), nH=nh, lines=lines, mult=mult[:2], tol=0.04))
        if clusters:
            title = _tags(by_cat["entry_information"][0]).get("Title", eid) if by_cat.get("entry_information") else eid
            name = cct.get("Name") if cct.get("Name") not in (None, ".", "?") else title
            return Compound(id=eid, name=str(name).replace("_", " ").strip(), clusters=clusters,
                            formula=str(cct.get("Formula", "")).replace(" ", ""),
                            mw=_num(cct.get("Formula_weight")), inchi=str(cct.get("InChI_code", "") or ""),
                            field_mhz=field_mhz, ecoli=bool(ecoli_ids and eid in ecoli_ids),
                            tags=["fragment-library"])
    return None


def parse_entry(entry: dict, ecoli_ids: set | None = None) -> Compound | None:
    """Parse one BMRB NMR-STAR entry into a :class:`Compound` (or ``None``)."""
    if len(entry) == 1 and "saveframes" not in entry:
        entry = next(iter(entry.values()))
    eid = entry.get("entry_id", "")
    by_cat = defaultdict(list)
    for sf in entry.get("saveframes", []):
        by_cat[sf["category"]].append(sf)
    if not by_cat.get("chem_comp"):
        return None
    try:
        comp = _parse_core(entry, ecoli_ids)
    except Exception:
        comp = None
    if comp is None or not comp.visible_clusters():
        comp = _from_annotated_peaks(eid, by_cat, ecoli_ids) or comp
    hsqc = _hsqc_peaks(by_cat)
    if comp is None:
        if not hsqc:
            return None
        cct = _tags(by_cat["chem_comp"][0])
        title = _tags(by_cat["entry_information"][0]).get("Title", eid) if by_cat.get("entry_information") else eid
        name = cct.get("Name") if cct.get("Name") not in (None, ".", "?") else title
        comp = Compound(id=eid, name=str(name).replace("_", " ").strip(), clusters=[],
                        inchi=str(cct.get("InChI_code", "") or ""), tags=["2D-only"])
    comp.solvent = _solvent(by_cat)
    if "fragment-library" in comp.tags:
        details = " ".join((r.get("Details") or "") for sf in by_cat.get("spectral_peak_list", [])
                           for r in _loop(sf, "_Peak_char")).upper()
        title = (_tags(by_cat["entry_information"][0]).get("Title", "") if by_cat.get("entry_information") else "")
        if "DMSO" in details or not any(a in details for a in ("D2O", "H2O")):
            comp.solvent = "DMSO"  # fragment screening libraries are measured in DMSO-d6
        if "fragment" in title.lower() and comp.solvent == "D2O":
            comp.solvent = "DMSO"
    comp.hsqc_exp = hsqc
    if eid.startswith("bmst"):
        comp.tags = list(dict.fromkeys(comp.tags + ["predicted"]))
        comp.source = "BMRB theoretical (DFT)"
    return comp


def build_from_cache(cache_dir, ecoli_table: str | Path | None = None,
                     progress=None) -> Library:
    """Parse every ``bmse*.json`` in ``cache_dir``.

    ``ecoli_table``: optional CSV with columns ``compound_id`` and
    ``is_ecoli_metabolite`` used to flag E. coli metabolites.
    """
    ecoli_ids = set()
    if ecoli_table and Path(ecoli_table).exists():
        t = pd.read_csv(ecoli_table, usecols=lambda c: c in ("compound_id", "is_ecoli_metabolite"))
        if "is_ecoli_metabolite" in t:
            ecoli_ids = set(t.loc[t["is_ecoli_metabolite"].astype(str).str.lower() == "true",
                                  "compound_id"])
    files = sorted(Path(cache_dir).glob("bmse*.json"))
    comps = []
    for k, f in enumerate(files):
        if progress and k % 200 == 0:
            progress(k, len(files), f.name)
        try:
            c = parse_entry(json.loads(f.read_text()), ecoli_ids)
        except Exception as exc:  # pragma: no cover - malformed entries
            log.warning("skipping %s: %s", f.name, exc)
            continue
        if c is not None and (c.visible_clusters() or c.hsqc_exp):
            comps.append(c)
    return Library(comps, {"source": "BMRB metabolomics (bmse entries)", "n_entries": len(comps),
                           "citation": "Ulrich EL et al. BioMagResBank. Nucleic Acids Res. 2008;36:D402-8"})
