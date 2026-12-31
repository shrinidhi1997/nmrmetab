"""GC-MS detection and identification on public runs of nine known standards (MetaboLights MTBLS4827).

QC mix of alkanes, phenol, methyleugenol, isovanillin and three FAMEs (0.01 mg/mL, partly heavily
diluted or degraded: the study is about quality control), 15 runs over six months in another
laboratory. Times are the published ones. Nothing in nmrmetab was tuned on these runs.
Get the data: nmrmetab repo get MTBLS4827 --match *.mzML --out DIR
Usage: python benchmarks/public_gcms_benchmark.py DIR/MTBLS4827 [--sources fiehnlib ...] [--limit N]
"""
import argparse
import logging
import time
import warnings
from pathlib import Path

import pandas as pd

from nmrmetab import gcms

# compound: published time (s), molecular formula, parts of accepted library names
TRUTH = {"n-Nonane": (226.6, "C9H20", ("nonane",)), "Phenol": (264.4, "C6H6O", ("phenol",)),
         "n-Decane": (273.0, "C10H22", ("decane",)), "n-Undecane": (317.8, "C11H24", ("undecane",)),
         "Methyleugenol": (436.7, "C11H14O2", ("eugenol", "dimethoxy")),
         "Isovanillin": (460.5, "C8H8O3", ("vanillin", "hydroxy-3-methoxybenz", "hydroxy-4-methoxybenz")),
         "Methyl hexadecanoate": (595.8, "C17H34O2", ("palmit", "hexadecanoic", "hexadecanoate")),
         "Methyl heptadecanoate": (621.8, "C18H36O2", ("margarat", "heptadecanoic", "heptadecanoate")),
         "Methyl octadecanoate": (646.6, "C19H38O2", ("stear", "octadecanoic", "octadecanoate"))}


def main():
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--sources", nargs="*", help="library file names to use (default: all installed)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    lib = gcms.load_gcms_libraries(sources=a.sources)
    cfg = gcms.MatchConfig()
    ix = gcms.LibraryIndex(lib, cfg)
    print(len(lib), "library spectra")
    rows = []
    for f in sorted(a.folder.rglob("*.mzML"))[: a.limit]:
        t0 = time.time()
        pk = gcms.detect_peaks(gcms.read_gcms(f))
        ids = gcms.identify_peaks(pk, ix, cfg)
        row = {"run": f.stem[:26], "peaks": len(pk)}
        for n, (t, formula, words) in TRUTH.items():
            k = min(range(len(pk)), key=lambda i: abs(pk[i].rt - t), default=None)
            if k is None or abs(pk[k].rt - t) > 3:
                row[n] = "-"
                continue
            r = ids.iloc[k]
            ok = str(r["formula"]).replace(" ", "") == formula and any(w in r["name"].lower() for w in words)
            row[n] = "ok" if ok else f"? {r['name'][:22]}"
        row["s"] = round(time.time() - t0, 1)
        rows.append(row)
    d = pd.DataFrame(rows)
    names = list(TRUTH)
    d.insert(2, "found", (d[names] != "-").sum(axis=1))
    d.insert(3, "correct", (d[names] == "ok").sum(axis=1))
    print(d.to_string(index=False, max_colwidth=26))
    print(f"found {d['found'].sum()}, correct {d['correct'].sum()} of {len(names) * len(d)}")


if __name__ == "__main__":
    main()
