"""Online library sources.

* **BMRB** – download / update metabolomics entries (``update_bmrb``) and
  rebuild the library from them.
* **KEGG** – organism membership: which compounds occur in the metabolic
  pathways of an organism (``annotate_organisms``). Any KEGG organism code
  works; :data:`ORGANISMS` lists common ones. Results are cached in
  ``~/.nmrmetab/kegg`` so later use works offline.
* **HMDB** – HMDB blocks automated downloads, so download the "NMR peak
  lists" archive in a browser (hmdb.ca → Downloads) and import it with
  :func:`import_hmdb_peaklists` (1D 1H and 2D HSQC files). HMDB data are free
  for academic use; they stay in your user library and are not redistributed.

All network access uses plain HTTPS GET requests to public APIs with a generic
user agent; no user data are sent.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .model import Cluster, Compound, Library, multiplet_from_lines, user_library_dir

UA = {"User-Agent": "python-urllib"}
log = logging.getLogger("nmrmetab")

ORGANISMS = {
    "eco": "Escherichia coli K-12 MG1655",
    "hsa": "Homo sapiens (human)",
    "mmu": "Mus musculus (mouse)",
    "rno": "Rattus norvegicus (rat)",
    "sce": "Saccharomyces cerevisiae (budding yeast)",
    "spo": "Schizosaccharomyces pombe (fission yeast)",
    "bsu": "Bacillus subtilis 168",
    "pae": "Pseudomonas aeruginosa PAO1",
    "ppu": "Pseudomonas putida KT2440",
    "sau": "Staphylococcus aureus N315",
    "mtu": "Mycobacterium tuberculosis H37Rv",
    "cgl": "Corynebacterium glutamicum",
    "lpl": "Lactiplantibacillus plantarum WCFS1",
    "stm": "Salmonella Typhimurium LT2",
    "vch": "Vibrio cholerae",
    "syn": "Synechocystis sp. PCC 6803 (cyanobacterium)",
    "ath": "Arabidopsis thaliana (plant)",
    "osa": "Oryza sativa (rice)",
    "zma": "Zea mays (maize)",
    "dme": "Drosophila melanogaster (fruit fly)",
    "cel": "Caenorhabditis elegans (nematode)",
    "dre": "Danio rerio (zebrafish)",
    "cre": "Chlamydomonas reinhardtii (alga)",
    "ncr": "Neurospora crassa (fungus)",
    "afm": "Aspergillus fumigatus (fungus)",
}


def _cache_dir() -> Path:
    d = user_library_dir() / "kegg"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get(url: str, timeout: float = 60, retries: int = 3) -> str:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf8", "replace")
        except Exception as exc:  # pragma: no cover - network
            last = exc
            time.sleep(1.5 * (k + 1))
    raise ConnectionError(f"could not download {url}: {last}")


# ------------------------------------------------------------------ KEGG
def kegg_pathway_compounds(refresh: bool = False) -> dict[str, set]:
    """map pathway id -> set of KEGG compound ids (cached)."""
    f = _cache_dir() / "pathway_compounds.json"
    if f.exists() and not refresh:
        return {k: set(v) for k, v in json.loads(f.read_text()).items()}
    txt = _get("https://rest.kegg.jp/link/compound/pathway")
    out: dict[str, set] = {}
    for line in txt.splitlines():
        if "\t" not in line:
            continue
        p, c = line.split("\t")
        out.setdefault(p.replace("path:", ""), set()).add(c.replace("cpd:", ""))
    f.write_text(json.dumps({k: sorted(v) for k, v in out.items()}))
    return out


def _kegg_link_table(target: str, source: str, refresh: bool = False) -> dict[str, set]:
    """Cached global KEGG link table source -> set(target), ids without prefixes."""
    f = _cache_dir() / f"link_{target}_{source}.json"
    if f.exists() and not refresh:
        return {k: set(v) for k, v in json.loads(f.read_text()).items()}
    txt = _get(f"https://rest.kegg.jp/link/{target}/{source}", timeout=180)
    out: dict[str, set] = {}
    for line in txt.splitlines():
        if "	" in line:
            a, b = line.split("	")
            out.setdefault(a.split(":")[-1], set()).add(b.split(":")[-1])
    f.write_text(json.dumps({k: sorted(v) for k, v in out.items()}))
    return out


def kegg_organism_compounds(org: str, refresh: bool = False) -> set[str]:
    """KEGG compounds that organism ``org`` can make or use: its genes ->
    orthologs (KO) -> reactions -> compounds (organism specific, unlike the
    generic reference pathway maps)."""
    org = org.strip().lower()
    f = _cache_dir() / f"org_{org}.json"
    if f.exists() and not refresh:
        return set(json.loads(f.read_text()))
    genes = _get(f"https://rest.kegg.jp/link/ko/{org}", timeout=180)
    kos = {line.split("	")[1].split(":")[-1] for line in genes.splitlines() if "	" in line}
    if not kos:
        raise ValueError(f"KEGG returned no genes for organism code '{org}'")
    ko_rxn = _kegg_link_table("reaction", "ko")
    rxn_cpd = _kegg_link_table("compound", "reaction")
    cpds = set()
    for ko in kos:
        for r in ko_rxn.get(ko, ()):
            cpds |= rxn_cpd.get(r, set())
    f.write_text(json.dumps(sorted(cpds)))
    return cpds


def kegg_organism_compounds_maps(org: str) -> set[str]:
    """Older, generic variant: all compounds of the organism's pathway maps."""
    org = org.strip().lower()
    txt = _get(f"https://rest.kegg.jp/list/pathway/{org}")
    maps = {"map" + re.sub(r"^[a-z]+", "", line.split("\t")[0].replace("path:", ""))
            for line in txt.splitlines() if "\t" in line}
    if not maps:
        raise ValueError(f"KEGG returned no pathways for organism code '{org}'")
    pc = kegg_pathway_compounds()
    cpds = set()
    for m in maps:
        cpds |= pc.get(m, set())
    return cpds


def annotate_organisms(lib: Library, orgs: list[str], progress=None) -> dict[str, int]:
    """Add organism codes to every compound whose KEGG id occurs in that
    organism's pathways. Returns the number of library compounds per organism."""
    counts = {}
    for i, org in enumerate(orgs):
        if progress:
            progress(i, len(orgs), f"KEGG {org}")
        cpds = kegg_organism_compounds(org)
        n = 0
        for c in lib:
            ids = {k.strip() for k in re.split(r"[;, ]", c.kegg or "") if k.strip()}
            if ids & cpds:
                if org not in c.organisms:
                    c.organisms.append(org)
                n += 1
        counts[org] = n
    if progress:
        progress(len(orgs), len(orgs), "done")
    return counts


def apply_cached_organisms(lib: Library) -> list[str]:
    """Annotate from whatever organism lists are already cached (offline)."""
    orgs = [p.stem[4:] for p in _cache_dir().glob("org_*.json")]
    if orgs:
        annotate_organisms(lib, orgs)
    return orgs


# ------------------------------------------------------------------ BMRB
def bmrb_entry_ids() -> list[str]:
    return json.loads(_get("https://api.bmrb.io/v2/list_entries?database=metabolomics"))


def update_bmrb(cache_dir, workers: int = 6, progress=None, limit: int | None = None) -> int:
    """Download BMRB metabolomics entries missing from ``cache_dir``."""
    from .bmrb import fetch_entry

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in cache_dir.glob("*.json")}
    todo = [i for i in bmrb_entry_ids() if i not in have][: limit or None]
    done = 0

    def one(eid):
        try:
            fetch_entry(eid, cache_dir)
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(workers) as ex:
        for ok in ex.map(one, todo):
            done += ok
            if progress:
                progress(done, len(todo), "BMRB")
    return done


def default_bmrb_cache() -> Path:
    return user_library_dir() / "bmrb_cache"


# ------------------------------------------------------------------ HMDB
_HMDB_NAME = re.compile(r"(HMDB\d{5,7})_nmr(oned|twod)_", re.I)


def _numeric_rows(text: str) -> list[list[float]]:
    rows = []
    for line in text.splitlines():
        parts = re.split(r"[\s,;]+", line.strip())
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except ValueError:
                pass
        if len(vals) >= 2:
            rows.append(vals)
    return rows


def _parse_hmdb_1d(text: str):
    """(ppm, intensity) lines of a 1D peak-list file, or None for 13C files."""
    rows = _numeric_rows(text)
    ppm, inten = [], []
    for r in rows:
        cand = [v for v in r[1:] if -1 < v < 230] if len(r) >= 3 else [r[0]]
        # common layouts: No ppm Hz height / No ppm height / No addr Hz ppm height
        if len(r) >= 5:
            p, h = r[3], r[4]
        elif len(r) == 4:
            p, h = r[1], r[3]
        elif len(r) == 3:
            p, h = r[1], r[2]
        else:
            p, h = r[0], r[1]
        if -1 < p < 230 and h > 0:
            ppm.append(p)
            inten.append(h)
    if not ppm:
        return None
    if "13C" in text[:600] or np.mean(np.array(ppm) > 14) > 0.3:
        return None
    return np.array(ppm), np.array(inten)


def _parse_hmdb_2d(text: str):
    rows = [r for r in _numeric_rows(text) if len(r) >= 2]
    pairs = []
    for r in rows:
        a, b = (r[1], r[2]) if len(r) >= 3 and abs(r[0] - round(r[0])) < 1e-9 and r[0] >= 1 else (r[0], r[1])
        pairs.append((a, b))
    if not pairs:
        return None
    arr = np.array(pairs)
    # heteronuclear if one axis is clearly 13C
    if np.mean(arr[:, 1] > 14) > 0.5:
        return [[float(h), float(c)] for h, c in arr if 0 <= h <= 12]
    if np.mean(arr[:, 0] > 14) > 0.5:
        return [[float(h), float(c)] for c, h in arr if 0 <= h <= 12]
    return None  # homonuclear (COSY/TOCSY) - not used as HSQC


def _multiplets(ppm, inten, field=500.0, max_gap_hz=18.0):
    order = np.argsort(-ppm)
    ppm, inten = ppm[order], inten[order]
    groups = [[0]]
    for i in range(1, len(ppm)):
        if (ppm[groups[-1][-1]] - ppm[i]) * field <= max_gap_hz:
            groups[-1].append(i)
        else:
            groups.append([i])
    out = []
    areas = np.array([inten[g].sum() for g in groups])
    unit = areas.min() if areas.min() > 0 else 1.0
    for g, a in zip(groups, areas):
        w = inten[g] / inten[g].sum()
        c = float(np.sum(ppm[g] * w))
        lines = [[round((p - c) * field, 3), round(float(x), 4)] for p, x in zip(ppm[g], w)]
        nh = max(1.0, round(a / unit))
        out.append(Cluster(ppm=round(c, 4), nH=float(min(nh, 9)), lines=lines,
                           mult=multiplet_from_lines(lines), tol=0.04))
    return out


def import_hmdb_peaklists(path, names: dict | None = None, progress=None) -> Library:
    """Import HMDB "NMR peak list" text files (a folder or the downloaded zip).

    Files are named ``HMDB<id>_nmroned_<...>.txt`` (1D) or ``..._nmrtwod_...``
    (2D). 1D 1H lists become multiplet clusters (proton counts estimated from
    relative areas, tag ``nH-estimated``); 2D heteronuclear lists become
    experimental HSQC peaks. ``names`` maps HMDB id -> compound name.
    """
    path = Path(path)
    files: list[tuple[str, str]] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if _HMDB_NAME.search(Path(n).name):
                    files.append((Path(n).name, z.read(n).decode("utf8", "replace")))
    else:
        for f in path.rglob("*.txt"):
            if _HMDB_NAME.search(f.name):
                files.append((f.name, f.read_text(errors="replace")))
    comps: dict[str, Compound] = {}
    for k, (fname, text) in enumerate(files):
        if progress and k % 200 == 0:
            progress(k, len(files), "HMDB")
        m = _HMDB_NAME.search(fname)
        hid, kind = m.group(1).upper(), m.group(2).lower()
        c = comps.setdefault(hid, Compound(id=hid, name=(names or {}).get(hid, hid), hmdb=hid,
                                           source="HMDB", tags=["HMDB", "nH-estimated"]))
        if kind == "oned":
            r = _parse_hmdb_1d(text)
            if r is not None and not c.clusters:
                c.clusters = _multiplets(*r)
        else:
            pairs = _parse_hmdb_2d(text)
            if pairs:
                c.hsqc_exp.extend(pairs)
    lib = Library([c for c in comps.values() if c.clusters or c.hsqc_exp],
                  {"source": "HMDB NMR peak lists (academic use)"})
    return lib


def import_peak_csv_library(csv_path, name_map: dict | None = None, source: str = "HMDB") -> Library:
    """Import a long-format peak table (``compound_id, [compound_name], shift_ppm,
    [intensity], [kegg_id]``), e.g. the table built by the earlier pipeline."""
    import pandas as pd

    d = pd.read_csv(csv_path)
    d = d[d.get("nucleus", "1H").astype(str).str.upper().eq("1H")] if "nucleus" in d else d
    comps = []
    for cid, g in d.groupby("compound_id"):
        ppm = g["shift_ppm"].to_numpy(float)
        inten = g["intensity"].fillna(1.0).to_numpy(float) if "intensity" in g else np.ones(len(g))
        inten = np.where(inten > 0, inten, 1e-3)
        nm = None
        if "compound_name" in g and g["compound_name"].notna().any():
            nm = str(g["compound_name"].dropna().iloc[0])
        nm = nm or (name_map or {}).get(str(cid), str(cid))
        kegg = str(g["kegg_id"].dropna().iloc[0]) if "kegg_id" in g and g["kegg_id"].notna().any() else ""
        comps.append(Compound(id=str(cid), name=nm, clusters=_multiplets(ppm, inten), kegg=kegg,
                              hmdb=str(cid) if str(cid).upper().startswith("HMDB") else "",
                              source=source, tags=[source, "nH-estimated"],
                              ecoli=bool(g["is_ecoli"].astype(str).str.lower().eq("true").any())
                              if "is_ecoli" in g else False))
    return Library(comps, {"source": f"{source} peak table ({Path(csv_path).name})"})


def hmdb_names_from_library(lib: Library) -> dict:
    """HMDB id -> name using cross-references already in the (BMRB) library."""
    out = {}
    for c in lib:
        for h in re.split(r"[;, ]", c.hmdb or ""):
            h = h.strip().upper()
            if h:
                if re.fullmatch(r"HMDB\d{5}", h):
                    h = "HMDB00" + h[4:]
                out[h] = c.name
    return out


# --------------------------------------------------------------- GISSMO (spin systems fitted to BMRB spectra)
GISSMO = "https://gissmo.bmrb.io"


def parse_gissmo(xml: str, peaks: str, base: Library | None = None, field: float = 600.0, sim: str = "") -> Compound:
    """One GISSMO entry -> compound with the exact line pattern at ``field`` MHz.

    ``xml``: ``spin_simulation.xml`` (fitted shifts of every proton); ``peaks``: CSV ppm,amplitude
    of the simulated lines. Lines are grouped by gaps; the proton number of a group is the
    number of spins whose shift lies in it, so no integral has to be estimated."""
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("unexpected XML content")
    root = ET.fromstring(xml)
    eid = (root.findtext("ID") or "").strip()
    # large systems are stored twice: as split matrices and as one "merged" matrix with all spins
    mats = list(root.iter("coupling_matrix"))
    merged = [m for m in mats if (m.findtext("label") or "").strip().lower() == "merged"]
    shifts = np.array([float(c.get("ppm")) for m in (merged[:1] or mats) for c in m.iter("cs")])
    xy = np.array(_numeric_rows(peaks), float)
    if not shifts.size or xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError(f"no spin system or lines in {eid}")
    xy = xy[np.argsort(xy[:, 0]), :2]
    xy = xy[xy[:, 1] >= 0.01 * xy[:, 1].max()]
    clusters = []
    for g in np.split(np.arange(len(xy)), np.flatnonzero(np.diff(xy[:, 0]) * field > 17) + 1):
        lo, hi = xy[g[0], 0] - 8.5 / field, xy[g[-1], 0] + 8.5 / field
        n = int(((shifts >= lo) & (shifts <= hi)).sum())
        if not n:
            continue
        x, h = xy[g, 0], xy[g, 1]
        c = float(np.average(x, weights=h))
        lines = [[round((a - c) * field, 3), round(float(b / h.sum()), 4)] for a, b in zip(x[::-1], h[::-1])]
        clusters.append(Cluster(ppm=round(c, 4), nH=float(n), lines=lines, mult=multiplet_from_lines(lines)))
    old = next((c for c in base or [] if c.id == eid), None)
    keep = {} if old is None else {k: getattr(old, k) for k in (
        "formula", "mw", "smiles", "kegg", "pubchem", "chebi", "hmdb", "ecoli", "ph", "c13", "hsqc_exp", "solvent",
        "organisms")}
    for c in clusters:                    # 13C shift, tolerance and pH sensitivity of the nearest BMRB multiplet
        near = min(old.clusters if old else [], key=lambda o: abs(o.ppm - c.ppm), default=None)
        if near is not None and abs(near.ppm - c.ppm) < 0.03:
            c.c_ppm, c.ch_type, c.tol, c.ph_sensitive, c.atoms = (near.c_ppm, near.ch_type, near.tol,
                                                                  near.ph_sensitive, list(near.atoms))
    return Compound(id=eid + (f"/{sim}" if sim not in ("", "simulation_1") else ""),
                    name=old.name if old else (root.findtext("name") or eid).strip(), clusters=clusters[::-1],
                    inchi=(old.inchi if old else "") or (root.findtext("InChI") or "").strip(), field_mhz=field, source="GISSMO", tags=["spin-system"],
                    **keep)


def slim_gissmo(xml: str) -> str:
    """Spin systems without the embedded simulated spectra (several MB per entry)."""
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("unexpected XML content")
    root = ET.fromstring(xml)
    for m in root.iter("coupling_matrix"):
        for e in list(m):
            if len(ET.tostring(e)) > 200_000:
                m.remove(e)
    return ET.tostring(root, encoding="unicode")


def fetch_gissmo(cache_dir, field: int = 600, workers: int = 3, progress=None, limit: int | None = None) -> int:
    """Download spin systems and line lists of the BMRB metabolites in GISSMO; returns the number of files present."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(re.findall(r"/entry/(bmse\d+)/(simulation_\d+)\"", _get(f"{GISSMO}/library"))))[:limit]

    def one(t):
        for path, ext in (("spin_simulation.xml", "xml"), (f"peaks/{int(field)}", f"{int(field)}.csv")):
            out = cache / f"{t[0]}_{t[1]}.{ext}"
            if out.exists():
                continue
            x = _get(f"{GISSMO}/entry/{t[0]}/{t[1]}/{path}")
            if ext == "xml":
                x = slim_gissmo(x)
            else:
                x = "ppm,amplitude\n" + "\n".join(
                    ",".join(m) for m in re.findall(r"<td>([-\d.]+)</td>\s*<td>([-\d.e]+)</td>", x))
            out.write_text(x, encoding="utf8")

    with ThreadPoolExecutor(workers) as ex:
        for i, f in enumerate([ex.submit(one, t) for t in ids]):
            try:
                f.result()
            except Exception as exc:
                log.warning("GISSMO entry %s: %s", ids[i], exc)
            if progress:
                progress(i + 1, len(ids), ids[i][0])
    return len(list(cache.glob("*.xml")))


def _same_conditions(new: Compound, old: Compound, limit: float = 0.1) -> bool:
    """Both entries describe the same signals. Resolved CH2 pairs move a centre by up to ~0.09 ppm;
    larger differences mean another pH / form of the compound or an incomplete spin system."""
    a = [c.ppm for c in new.clusters]
    b = [c.ppm for c in old.clusters if not c.exch]
    if not a or not b:
        return False
    d = np.abs(np.subtract.outer(a, b))
    return bool(d.min(axis=1).max() <= limit and d.min(axis=0).max() <= limit)


def build_gissmo(cache_dir, base: Library, field: int = 600) -> Library:
    """Library of the fetched spin systems. An entry whose signals disagree with the measured BMRB
    entry of the same compound is left out, so the measured one stays in use."""
    out, known, by_id = [], {c.group_key for c in base if c.aqueous}, {c.id: c for c in base}
    for x in sorted(Path(cache_dir).glob("*.xml")):
        p = x.with_name(f"{x.stem}.{int(field)}.csv")
        if not p.exists():
            continue
        try:
            c = parse_gissmo(x.read_text(encoding="utf8"), p.read_text(encoding="utf8"), base, field,
                             x.stem.split("_", 1)[1])
        except (ValueError, ET.ParseError) as exc:
            log.warning("GISSMO %s skipped: %s", x.stem, exc)
            continue
        old = by_id.get(c.id)
        if not c.clusters or (c.group_key in known if old is None else not _same_conditions(c, old)):
            log.info("GISSMO %s (%s) not used: differs from the measured entry", c.id, c.name)
            continue
        out.append(c)
    return Library(out, {"source": f"GISSMO spin systems at {field} MHz",
                         "citation": "Dashti H et al. Anal Chem 2017;89:12201; 2018;90:10646"})


def install_gissmo(cache_dir=None, field: int = 600, progress=None) -> tuple[int, Path]:
    """Fetch the GISSMO spin systems (~20-30 min the first time; resumes) and install them as a user
    library, where they replace the peak-table entries of the same BMRB compounds."""
    from .model import load_default_library, user_library_dir
    cache = Path(cache_dir or user_library_dir() / "gissmo_cache")
    fetch_gissmo(cache, field, progress=progress)
    lib = build_gissmo(cache, load_default_library(), field)
    if not len(lib):
        raise OSError("no GISSMO entries could be downloaded - check the internet connection and try again")
    out = user_library_dir() / "gissmo.json.gz"
    lib.save(out)
    return len(lib), out
