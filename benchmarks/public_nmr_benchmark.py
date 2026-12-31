"""NMR identification on public spectra of a known mixture (MetaboLights MTBLS6263, CASMDB).

22 metabolites (0.1 mM; aspartate 0.05, glutamate 0.025 mM) + TSP in phosphate buffer, 600 / 700 /
800 MHz at pH 7.2 / 7.4 / 7.6. Nothing in nmrmetab was tuned on these spectra.
Get the data: nmrmetab repo get MTBLS6263 --out DIR
Usage: python benchmarks/public_nmr_benchmark.py DIR/MTBLS6263 [--only 60074 ...] [--extra lib.json.gz ...]
"""
import argparse
import json
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nmrmetab as nm
from nmrmetab import repository
from nmrmetab.core.pipeline import ProcessingConfig, process_spectrum
from nmrmetab.identify import identify
from nmrmetab.library import Library, load_default_library

TRUTH = ["Citric acid", "Creatine", "Creatinine", "D-Glucose", "Glycine", "L-Alanine", "L-Aspartic acid", "L-Arginine",
         "L-Asparagine", "L-Glutamic acid", "L-Glutamine", "L-Histidine", "L-Isoleucine", "L-Leucine", "L-Lysine",
         "L-Methionine", "L-Phenylalanine", "L-Proline", "L-Serine", "L-Threonine", "L-Tyrosine", "L-Valine"]


def run(job):
    folder, extra = job
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    t0 = time.time()
    base = load_default_library()
    key = {t: base.search(t)[0].group_key for t in TRUTH}
    lib = base if not extra else Library(list(base), dict(base.meta))
    for f in extra:
        for c in Library.load(f):
            lib.add(c)
    s = process_spectrum(nm.read(folder), ProcessingConfig(reference_compound="DSS"))
    t = identify(s, lib, reference={"ppm": 0, "nH": 9, "conc_mM": 0.1})["consensus"]
    by = {c.id: c.group_key for c in lib}
    t = t.assign(key=t["compound_id"].map(by).fillna(t["compound"].str.lower())).drop_duplicates("key").reset_index(drop=True)
    conf = dict(zip(t["key"], t["confidence"]))
    true = set(key.values())
    t = t[~t["compound"].isin(["DSS", "TSP", "DSS-d6"])].reset_index(drop=True)
    out = {"spectrum": Path(folder).name, "MHz": round(s.sf), "seconds": round(time.time() - t0)}
    for lim in (0.5, 0.8):
        out[f"found>={lim}"] = sum(conf.get(k, 0) >= lim for k in true)
        out[f"other>={lim}"] = int(((t["confidence"] >= lim) & ~t["key"].isin(true)).sum())
    out["in top 22"] = sum(k in true for k in t["key"][:22])
    out["missed"] = [n for n, k in key.items() if conf.get(k, 0) < 0.5]
    out["others"] = [n for n, c, k in zip(t["compound"], t["confidence"], t["key"]) if c >= 0.8 and k not in true]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args()
    jobs = []
    for z in sorted(a.folder.glob("FILES/*.zip")):
        if a.only and z.stem not in a.only:
            continue
        d = z.parent / "unpacked"
        if not (d / z.stem).exists():
            repository.unzip(z, d)
        jobs.append((str(d / z.stem), a.extra))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs))
    for r in res:
        print(r)
    n = len(res)
    print("mean of 22:", {k: round(sum(r[k] for r in res) / n, 1) for k in res[0] if k.startswith(("found", "other>", "in"))})
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
