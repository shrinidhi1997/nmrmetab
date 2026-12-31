"""GC-MS identification benchmark on the Supelco 37-component FAME mix.

Truth: certified composition + retention times fixed by the saturated ladder
(molecular ions checked). Library names are scored without any help from the
retention data, so the result measures peak detection + library search.
Usage: python benchmarks/gcms_fame_benchmark.py RUN.mzML [...] [--index idx.pkl] [--json out.json]
"""
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

# retention times (min) of the mix with the GC method it was run with (hexane); C4:0 elutes in the solvent
RT = {"C6:0": 5.01, "C8:0": 13.71, "C10:0": 20.99, "C11:0": 23.865, "C12:0": 26.463, "C13:0": 28.877, "C14:1": 30.865,
      "C14:0": 31.135, "C15:1": 33.02, "C15:0": 33.27, "C16:1": 34.89, "C16:0": 35.30, "C17:1": 36.85, "C17:0": 37.24,
      "C18:3n6": 38.22, "C18:2": 38.515, "C18:1c": 38.627, "C18:1t": 38.745, "C18:0": 39.09, "C20:4n6": 41.43,
      "C20:5n3": 41.57, "C20:3n6": 41.74, "C20:2": 42.06, "C20:1": 42.138, "C20:0": 42.56, "C21:0": 44.195,
      "C22:6n3": 44.63, "C22:2": 45.328, "C22:1": 45.385, "C22:0": 45.765, "C23:0": 47.28, "C24:1": 48.40, "C24:0": 48.734}
BG = [40, 44, 207, 208, 209, 221, 267, 281, 282, 341, 355]


def score(peaks, ident, truth, matches, window=(4.0, 54.0)):
    rows, used = [], set()
    for lip, t in RT.items():
        r = truth[lip]
        near = [k for k, p in enumerate(peaks) if abs(p.rt / 60 - t) <= (0.075 if t < 15 else 0.045) and k not in used]
        k = min(near, key=lambda k: abs(peaks[k].rt / 60 - t)) if near else None
        nm = ""
        if k is not None:
            used.add(k); nm = str(ident.iloc[k]["name"])
        rows.append({"lipid": lip, "rt": t, "detected": k is not None, "name": nm,
                     "correct": k is not None and matches(nm, r[0], r[1]),
                     "mf": None if k is None else ident.iloc[k].get("match_factor"),
                     "conf": None if k is None else ident.iloc[k].get("confidence")})
    extra = [k for k, p in enumerate(peaks) if k not in used and window[0] <= p.rt / 60 <= window[1]]
    late = [k for k, p in enumerate(peaks) if p.rt / 60 > window[1]]
    named = sum(float(ident.iloc[k].get("confidence") or 0) >= 0.5 for k in extra + late)
    return pd.DataFrame(rows), len(extra), len(late), named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--index"); ap.add_argument("--json")
    ap.add_argument("--quiet", action="store_true"); ap.add_argument("--strict", action="store_true")
    ap.add_argument("--truth-src", help="folder with nmrmetab/gcms/standards.py (to score older versions)")
    a = ap.parse_args()
    from nmrmetab import gcms
    if a.truth_src:
        import importlib.util
        sp = importlib.util.spec_from_file_location("nmrmetab.gcms.standards",
                                                    Path(a.truth_src) / "nmrmetab/gcms/standards.py")
        st = importlib.util.module_from_spec(sp); sys.modules[sp.name] = st; sp.loader.exec_module(st)
    else:
        from nmrmetab.gcms import standards as st
    truth = {r.lipid: (r.carbons, r.db) for r in st.FAME37.itertuples()}
    kw = {"ignore_mz": tuple(BG), "mz_min": 41} if hasattr(gcms.MatchConfig, "ignore_mz") else {}
    mc = gcms.MatchConfig(min_library_ions=5, mw_check=True, **kw) if a.strict else gcms.MatchConfig(**kw)
    if a.index and Path(a.index).exists():
        idx = pickle.load(open(a.index, "rb")); idx.cfg = mc
    else:
        idx = gcms.LibraryIndex(gcms.load_gcms_libraries(), mc)
        if a.index:
            pickle.dump(idx, open(a.index, "wb"))
    out = {}
    for f in a.runs:
        t = time.time()
        c, peaks, ident = gcms.analyse_one(f, idx, gcms.GCMSConfig(exclude_mz=BG), mc, contaminants=gcms.ContaminantConfig())
        df, extra, late, named = score(peaks, ident, truth, st.fame_name_matches)
        s = dict(detected=int(df.detected.sum()), correct=int(df.correct.sum()), of=len(df), peaks=len(peaks),
                 extra_4_54min=extra, noise_after_54min=late, false_named=named, seconds=round(time.time() - t, 1))
        out[Path(f).stem] = s
        print(Path(f).stem, s)
        if not a.quiet:
            print(df.to_string(index=False, formatters={"name": lambda x: x[:52]}))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
