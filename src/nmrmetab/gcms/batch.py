"""GC-MS batch analysis: detect + identify peaks in every run, align them
across samples and build a compounds x samples area table (optionally
normalised to an internal standard such as ribitol, or to the total area)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .io import Chromatogram, read_gcms
from .match import LibraryIndex, MatchConfig, identify_peaks
from .processing import (GCMSConfig, align_retention_times, apply_rt_alignment, assign_ri, detect_peaks,
                         find_markers, noise_level, recover_hidden_peaks)
from .standards import apply_reference


@dataclass
class GCMSResult:
    chromatograms: dict = field(default_factory=dict)    # sample -> Chromatogram
    peaks: dict = field(default_factory=dict)            # sample -> list[GCPeak]
    identifications: dict = field(default_factory=dict)  # sample -> DataFrame
    table: pd.DataFrame | None = None                    # samples x compounds (areas)
    aligned: pd.DataFrame | None = None                  # feature annotations
    notes: list = field(default_factory=list)
    markers: dict = field(default_factory=dict)          # sample -> DataFrame of retention markers
    contaminants: pd.DataFrame | None = None             # removed / flagged features
    warps: dict = field(default_factory=dict)            # sample -> raw rt -> aligned rt
    failures: list = field(default_factory=list)         # runs that could not be analysed (item, message)
    filled: pd.DataFrame | None = None                   # True where an area was gap-filled


def _identify(peaks, index, mcfg, ri_system):
    if index is not None and len(index):
        return identify_peaks(peaks, index, mcfg, ri_system=ri_system)
    return pd.DataFrame([p.as_dict() for p in peaks]).assign(name="unknown", confidence=0.0)


def analyse_one(src, index: LibraryIndex | None, gcfg: GCMSConfig | None = None,
                mcfg: MatchConfig | None = None, alkanes=None, ri_system="kovats", sample_id=None,
                contaminants=None, reference=None):
    """Detect, (optionally) clean up contaminants and identify the peaks of one run.

    ``contaminants`` (ContaminantConfig): flags contaminant peaks, recovers
    small peaks hidden under large ones (subtracting the contaminant) and, with
    ``action='remove'``, drops the contaminant peaks.
    ``reference`` (standards.Reference): authentic standards measured with the same
    method; agreement in retention time and spectrum names the peak (MSI level 1)."""
    gcfg = gcfg or GCMSConfig()
    if gcfg.exclude_mz:       # masses taken out of the data must not count against the library spectra
        mcfg = replace(mcfg or (index.cfg if index is not None else MatchConfig()),
                       ignore_mz=tuple(int(m) for m in gcfg.exclude_mz))
    c = src if isinstance(src, Chromatogram) else read_gcms(src, sample_id=sample_id)
    peaks = detect_peaks(c, gcfg)
    assign_ri(peaks, alkanes)
    ident = _identify(peaks, index, mcfg, ri_system)
    if contaminants is not None and contaminants.enabled and peaks:
        from .contaminants import flag_identifications
        ident = flag_identifications(ident, peaks, contaminants)
        if contaminants.recover:
            big = [k for k, cat in enumerate(ident["contaminant"]) if cat and peaks[k].snr >= contaminants.min_contaminant_snr]
            new = recover_hidden_peaks(c, peaks, big, gcfg, min_snr=contaminants.recover_snr,
                                       max_half_window_s=contaminants.recover_window_s) if big else []
            if new:
                assign_ri(new, alkanes)
                nid = flag_identifications(_identify(new, index, mcfg, ri_system), new, contaminants)
                peaks = peaks + new
                ident = pd.concat([ident, nid], ignore_index=True)
                o = np.argsort([p.rt for p in peaks], kind="stable")
                peaks = [peaks[k] for k in o]
                ident = ident.iloc[o].reset_index(drop=True)
        ident["recovered"] = [p.recovered for p in peaks]
        if contaminants.action == "remove":
            keep = ident["contaminant"].eq("").to_numpy()
            gone = ident.loc[~keep, [c_ for c_ in ("rt_min", "name", "contaminant", "area", "top_ions")
                                     if c_ in ident]].assign(sample=c.sample_id)
            peaks = [p for p, k in zip(peaks, keep) if k]
            ident = ident[keep].reset_index(drop=True)
            ident.attrs["removed_contaminants"] = gone.reset_index(drop=True)
        for k, p in enumerate(peaks):
            p.index = k
        ident["peak"] = range(len(ident))
    if reference is not None:
        ident = apply_reference(ident, peaks, reference)
    return c, peaks, ident


def find_named_standards(peaks, ident, standards: pd.DataFrame, tol_s: float = 20.0) -> dict:
    """Locate user retention standards (columns ``name``, ``rt_min``; e.g. ribitol,
    d27-myristic acid, spiked FAMEs) in one run: an identified peak whose name
    contains the standard name, else the largest peak within ``tol_s`` of the
    expected time. Returns name -> rt_s."""
    out = {}
    for _, r in standards.iterrows():
        name, t0 = str(r["name"]), float(r["rt_min"]) * 60
        best = None
        if ident is not None and not ident.empty:
            hit = ident["name"].astype(str).str.lower().str.contains(name.lower(), regex=False)
            cand = [(abs(peaks[k].rt - t0), k) for k in np.nonzero(hit.to_numpy())[0] if k < len(peaks)]
            cand = [x for x in cand if x[0] <= 3 * tol_s]
            if cand:
                best = peaks[min(cand)[1]]
        if best is None:
            near = [p for p in peaks if abs(p.rt - t0) <= tol_s]
            if near:
                best = max(near, key=lambda p: p.height)
        if best is not None:
            best.marker = best.marker or f"standard {name}"
            out[name] = best.rt
    return out


def _unit(mz, it):
    """Unit vector of a spectrum (square-root intensities, nominal masses)."""
    v = np.zeros(1001)
    np.maximum.at(v, np.clip(np.round(mz).astype(int), 0, 1000), np.sqrt(np.asarray(it, float)))
    n = np.linalg.norm(v)
    return v / n if n else v


def _rt(p):
    return p.rt_aligned if p.rt_aligned is not None else p.rt


def align_samples(peaks: dict, idents: dict, rt_tol_s: float = 3.0, min_confidence: float = 0.5,
                  min_similarity: float = 0.85, use_ri: bool = True, ri_tol: float = 10.0) -> tuple:
    """Group peaks across samples into features.

    Identified peaks (confidence >= ``min_confidence``) are merged by name within
    3 x ``rt_tol_s``; everything else by retention time (or RI) and spectral
    similarity, so synonyms, isomers and unnamed peaks of one compound end in one
    feature (most confident name; the others in ``also_named``). Returns (areas samples x features, feature annotation table)."""
    feats = []   # dict(name, rt, ri, mz, it, members{sample: area}, conf)
    for sid, plist in peaks.items():
        idf = idents.get(sid)
        for k, p in enumerate(plist):
            row = idf.iloc[k] if idf is not None and k < len(idf) else None
            conf = float(row["confidence"]) if row is not None and pd.notna(row.get("confidence")) else 0.0
            name = str(row["name"]) if row is not None and conf >= min_confidence else None
            best, bestd = None, np.inf
            vec = _unit(p.mz, p.intensity)
            if name:
                for f in feats:
                    d = abs(f["rt"] - _rt(p))
                    if f["name"] == name and d <= 3 * rt_tol_s and d < bestd:
                        best, bestd = f, d
            if best is None:
                # same time and same spectrum = same compound, also when one run names it with a
                # synonym or isomer and another run leaves it unknown
                for f in feats:
                    if sid in f["members"]:
                        continue
                    if use_ri and p.ri is not None and f["ri"] is not None:
                        d = abs(f["ri"] - p.ri)
                        ok = d <= ri_tol
                    else:
                        d = abs(f["rt"] - _rt(p))
                        ok = d <= rt_tol_s
                    need = max(min_similarity, 0.9) if name and f["named"] else min_similarity
                    if ok and d < bestd and float(vec @ f["vec"]) >= need:
                        best, bestd = f, d
            if best is not None and sid in best["members"]:
                if best["name"] == name and best["named"]:
                    best["members"][sid] += p.area   # split peak of the same compound
                    continue
                best = None
            if best is None:
                feats.append({"name": name, "named": bool(name), "rt": _rt(p), "ri": p.ri, "mz": p.mz,
                              "it": p.intensity, "members": {sid: p.area}, "conf": [conf], "top": conf,
                              "model_ion": p.model_ion, "vec": vec, "other": set()})
            else:
                n = len(best["members"])
                best["rt"] = (best["rt"] * n + _rt(p)) / (n + 1)
                if p.ri is not None and best["ri"] is not None:
                    best["ri"] = (best["ri"] * n + p.ri) / (n + 1)
                best["members"][sid] = p.area
                if name:
                    if not best["named"]:
                        best["conf"] = []                     # the unnamed members had no confidence
                    best["conf"].append(conf)
                    if best["name"] != name:
                        if conf > best["top"] or not best["named"]:
                            best["other"].add(best["name"])
                            best["name"], best["top"] = name, conf
                        else:
                            best["other"].add(name)
                    best["named"] = True
                elif not best["named"]:
                    best["conf"].append(conf)
    rows, cols = [], {}
    for f in sorted(feats, key=lambda f: f["rt"]):
        label = f["name"] or f"unknown RT {f['rt'] / 60:.2f}"
        base, i = label, 2
        while label in cols:
            label = f"{base} #{i}"
            i += 1
        cols[label] = f["members"]
        rows.append({"feature": label, "rt_min": round(f["rt"] / 60, 3),
                     "ri": None if f["ri"] is None else round(f["ri"], 1), "identified": f["named"],
                     "mean_confidence": round(float(np.mean(f["conf"])), 3), "n_samples": len(f["members"]),
                     "model_ion": f["model_ion"], "also_named": "; ".join(sorted(x for x in f["other"] if x)),
                     "top_ions": " ".join(str(int(round(m))) for m in f["mz"][np.argsort(-f["it"])[:5]])})
    table = pd.DataFrame(cols).reindex(list(peaks)).fillna(0.0)
    return table, pd.DataFrame(rows)


def normalise_areas(table: pd.DataFrame, method: str = "none", internal_standard: str | None = None):
    """none | total (each sample sums to 1) | internal standard (divide by its area)."""
    if method == "total":
        return table.div(table.sum(axis=1).replace(0, np.nan), axis=0)
    if method == "internal_standard" and internal_standard:
        cols = [c for c in table.columns if internal_standard.lower() in c.lower()]
        if not cols:
            raise ValueError(f"internal standard '{internal_standard}' not found among the features")
        ref = table[cols[0]].replace(0, np.nan)
        return table.drop(columns=[cols[0]]).div(ref, axis=0)
    return table


def analyse(paths, library=None, gcfg: GCMSConfig | None = None, mcfg: MatchConfig | None = None,
            alkanes=None, ri_system="kovats", sample_ids=None, identified_only: bool = False,
            normalisation: str = "none", internal_standard: str | None = None, progress=None,
            index: LibraryIndex | None = None, scope=None, contaminants=None, groups=None,
            alignment: str = "none", standards: pd.DataFrame | None = None, rt_tol_s: float = 3.0,
            gap_fill: bool = False, merge_derivatives: bool = False, reference=None) -> GCMSResult:
    """Batch analysis.

    ``scope`` (LibraryScope): data type / sample type / organism focus.
    ``contaminants`` (ContaminantConfig): flag/remove artefacts, recover hidden peaks;
    with ``groups`` (sample -> group) blank-run features are also removed.
    ``alignment``: none | alkanes | fames | standards - detect the markers in every
    run (``standards``: DataFrame name, rt_min) and warp retention times
    piecewise-linearly onto the run with most markers before grouping peaks.
    With ``fames`` and no ``alkanes`` ladder, each run's FAMEs also give Fiehn RIs.
    ``gap_fill``: re-integrate features missed by peak detection in some runs
    from the raw data (quant ion at the expected time, MZmine/MS-DIAL style).
    ``merge_derivatives``: sum the derivative forms / isomers of one metabolite
    (e.g. glucose MeOX-TMS syn and anti) into a single feature."""
    mcfg = mcfg or MatchConfig()
    if index is None and library is not None and len(library):
        index = LibraryIndex(library, mcfg, scope=scope)
    res = GCMSResult()
    if scope is not None and getattr(scope, "active", False) and index is not None:
        res.notes.append(f"library scope {scope.describe()}: {int(index.in_scope.sum())} of {len(index)} "
                         f"spectra in scope")
    for i, src in enumerate(paths):
        sid = sample_ids[i] if sample_ids else None
        if progress:
            progress(i, len(paths), str(getattr(src, "sample_id", src)))
        try:
            c, peaks, ident = analyse_one(src, index, gcfg, mcfg, alkanes, ri_system, sid, contaminants, reference)
        except Exception as exc:
            if len(paths) == 1:
                raise
            from .. import errorlog
            item = str(getattr(src, "sample_id", src))
            errorlog.record(exc, operation="GC-MS batch analysis", item=item)
            res.failures.append({"item": item, "message": str(exc)})
            res.notes.append(f"{item} could not be analysed: {exc}")
            continue
        res.chromatograms[c.sample_id] = c
        res.peaks[c.sample_id] = peaks
        res.identifications[c.sample_id] = ident
    if res.peaks:
        table, ann = build_table(res, alignment=alignment, standards=standards, alkanes=alkanes,
                                 contaminants=contaminants, groups=groups, rt_tol_s=rt_tol_s,
                                 gap_fill=gap_fill, merge_derivatives=merge_derivatives)
        if identified_only:
            keep = ann.loc[ann["identified"], "feature"]
            table, ann = table[keep], ann[ann["identified"]]
        try:
            table = normalise_areas(table, normalisation, internal_standard)
        except ValueError as exc:
            res.notes.append(str(exc))
        res.table, res.aligned = table, ann
    if progress:
        progress(len(paths), len(paths), "done")
    return res


def build_table(res: GCMSResult, alignment: str = "none", standards=None, alkanes=None, contaminants=None,
                groups=None, rt_tol_s: float = 3.0, min_confidence: float = 0.5, gap_fill: bool = False,
                merge_derivatives: bool = False, tick=None):
    """Retention markers -> RT alignment -> cross-sample features -> contaminant
    features. Fills ``res.markers`` / ``res.contaminants`` / ``res.notes`` and
    returns (areas, feature annotations)."""
    anchors = {}
    res.warps, res.filled = {}, None
    for sid, peaks in res.peaks.items():
        ident = res.identifications.get(sid)
        if alignment in ("alkanes", "fames"):
            lad = find_markers(res.chromatograms.get(sid), peaks, alignment)
            res.markers[sid] = lad
            anchors[sid] = {f"C{int(n)}": t for n, t in zip(lad["carbon"], lad["rt_s"])}
            if alignment == "fames" and alkanes is None and len(lad) >= 2:
                assign_ri(peaks, lad[["ri", "rt_s"]])
                if ident is not None and len(ident) == len(peaks):
                    ident["ri"] = [None if p.ri is None else round(p.ri, 1) for p in peaks]
        elif alignment == "standards" and standards is not None and len(standards):
            a = find_named_standards(peaks, ident, standards)
            anchors[sid] = a
            res.markers[sid] = pd.DataFrame({"name": list(a), "rt_s": list(a.values())})
    for plist in res.peaks.values():
        for p in plist:
            p.rt_aligned = None
    if anchors:
        warps = align_retention_times({k: v for k, v in anchors.items() if v})
        res.warps = warps
        apply_rt_alignment(res.peaks, warps)
        for sid, plist in res.peaks.items():
            idf = res.identifications.get(sid)
            if idf is not None and len(idf) == len(plist):
                idf["rt_aligned_min"] = [None if p.rt_aligned is None else round(p.rt_aligned / 60, 4) for p in plist]
                idf["marker"] = [p.marker for p in plist]
        res.notes.append(f"RT alignment ({alignment}): markers per run " +
                         ", ".join(f"{k}={len(v)}" for k, v in anchors.items()))
    table, ann = align_samples(res.peaks, res.identifications, rt_tol_s=rt_tol_s, min_confidence=min_confidence)
    if contaminants is not None and contaminants.enabled:
        table, ann, removed = _feature_contaminants(table, ann, res, contaminants, groups)
        per_run = [idf.attrs["removed_contaminants"] for idf in res.identifications.values()
                   if "removed_contaminants" in idf.attrs and len(idf.attrs["removed_contaminants"])]
        parts = ([removed.rename(columns={"feature": "name"}).assign(sample="(feature)")] if len(removed) else []) + per_run
        res.contaminants = pd.concat(parts, ignore_index=True) if parts else removed
    if gap_fill:
        table, res.filled = fill_gaps(res, table, ann, rt_tol_s=rt_tol_s, tick=tick)
        n = int(res.filled.to_numpy().sum())
        ann = ann.assign(n_filled=[int(res.filled[f].sum()) if f in res.filled else 0 for f in ann["feature"]])
        res.notes.append(f"gap filling: {n} missing areas re-integrated from the raw data")
    if merge_derivatives:
        table, ann = merge_derivative_forms(table, ann)
        if res.filled is not None:
            res.filled = res.filled.T.groupby(_merge_key_map(res.filled.columns, ann)).any().T
    return table, ann


# ----------------------------------------------------------------- gap filling
def _xic_area(c: Chromatogram, mz: float, t_s: float, tol_s: float, half_window_s: float, trace=None):
    """Area of the quant-ion trace peak nearest ``t_s`` (apex within ``tol_s``),
    above a straight baseline between its edges; returns (area, apex S/N, apex rt)."""
    y, noise = trace if trace is not None else (c.eic(mz), None)
    rt = c.rt
    if y.size < 5:
        return 0.0, 0.0, None
    win = np.nonzero(np.abs(rt - t_s) <= tol_s)[0]
    if win.size == 0:
        return 0.0, 0.0, None
    i = int(win[np.argmax(y[win])])
    lo_lim = np.searchsorted(rt, rt[i] - half_window_s)
    hi_lim = min(np.searchsorted(rt, rt[i] + half_window_s), rt.size - 1)
    left = i
    while left > lo_lim and y[left - 1] <= y[left]:
        left -= 1
    right = i
    while right < hi_lim and y[right + 1] <= y[right]:
        right += 1
    if right - left < 2:
        return 0.0, 0.0, None
    base = np.interp(rt[left:right + 1], [rt[left], rt[right]], [y[left], y[right]])
    sig = np.clip(y[left:right + 1] - base, 0, None)
    area = float(np.trapezoid(sig, rt[left:right + 1]))
    noise = noise if noise is not None else noise_level(y)
    return area, float((y[i] - max(y[left], y[right])) / noise), float(rt[i])


def fill_gaps(res: GCMSResult, table: pd.DataFrame, ann: pd.DataFrame, rt_tol_s: float = 3.0,
              half_window_s: float = 6.0, min_snr: float = 5.0, tick=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill zero areas: integrate the feature's quant ion (model ion, else its
    base ion) around the expected retention time in the raw run. The ion area is
    put on the scale of the detected areas through the median area / ion-area
    ratio of the runs where the feature was found. Filled only when the ion
    peak has S/N >= ``min_snr``. Returns (table, filled mask)."""
    table = table.copy()
    filled = pd.DataFrame(False, index=table.index, columns=table.columns)
    info = ann.set_index("feature")
    traces: dict = {}         # (run, m/z) -> (ion trace, noise): each trace is extracted once
    clocks: dict = {}         # run -> (aligned, raw) time grid

    def area(s, mz, t_al):
        if (s, mz) not in traces:
            if tick:
                tick()
            y = res.chromatograms[s].eic(mz)
            traces[s, mz] = (y, noise_level(y))
        if s not in clocks:
            w, grid = res.warps.get(s), res.chromatograms[s].rt
            if w is None:
                clocks[s] = None
            else:
                wt = np.asarray(w(grid), float)
                o = np.argsort(wt)
                clocks[s] = (wt[o], grid[o])
        t = t_al if clocks[s] is None else float(np.interp(t_al, *clocks[s]))
        return _xic_area(res.chromatograms[s], mz, t, rt_tol_s, half_window_s, traces[s, mz])

    for f in table.columns:
        if f not in info.index:
            continue
        row = info.loc[f]
        mz = row.get("model_ion")
        if mz is None or not np.isfinite(float(mz) if mz is not None else np.nan):
            ions = str(row.get("top_ions", "")).split()
            if not ions:
                continue
            mz = float(ions[0])
        mz = float(mz)
        t_al = float(row["rt_min"]) * 60
        missing = [s for s in table.index if table.at[s, f] <= 0 and s in res.chromatograms]
        if not missing:
            continue
        ratios = []
        for s in table.index:
            if table.at[s, f] > 0 and s in res.chromatograms:
                a, snr, _ = area(s, mz, t_al)
                if a > 0 and snr >= min_snr:
                    ratios.append(table.at[s, f] / a)
        if not ratios:
            continue
        k = float(np.median(ratios))
        for s in missing:
            a, snr, _ = area(s, mz, t_al)
            if a > 0 and snr >= min_snr:
                table.at[s, f] = a * k
                filled.at[s, f] = True
    return table, filled


# ------------------------------------------------------- derivative merging
def _merge_key_map(features, ann: pd.DataFrame) -> dict:
    m = {}
    merged = ann.set_index("feature")["merged_from"] if "merged_from" in ann else pd.Series(dtype=object)
    for new, src in merged.items():
        for f in str(src).split("; "):
            m[f] = new
    return {f: m.get(f, f) for f in features}


def merge_derivative_forms(table: pd.DataFrame, ann: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum identified features that are forms of one metabolite (derivatives with
    different numbers of TMS groups, MeOX syn/anti isomers, split peaks) - the
    "unique metabolite" table of the Fiehn/MS-DIAL workflows."""
    from .scope import name_key, parent_name
    ann = ann.copy()
    keys = {}
    for _, r in ann.iterrows():
        if not bool(r.get("identified", False)):
            continue
        base = str(r["feature"]).split(" #")[0]
        keys.setdefault(name_key(base), []).append(r["feature"])
    out = table.copy()
    drop_rows = []
    ann["merged_from"] = ""
    for k, feats in keys.items():
        feats = [f for f in feats if f in out.columns]
        if len(feats) < 2:
            continue
        name = parent_name(str(feats[0]).split(" #")[0])
        biggest = max(feats, key=lambda f: out[f].sum())
        total = out[feats].sum(axis=1)
        out = out.drop(columns=feats)
        label = name if name not in out.columns else f"{name} (merged)"
        out[label] = total
        i = ann.index[ann["feature"] == biggest][0]
        ann.at[i, "merged_from"] = "; ".join(feats)
        ann.at[i, "feature"] = label
        drop_rows += [j for j in ann.index[ann["feature"].isin(feats)] if j != i]
    ann = ann.drop(index=drop_rows).sort_values("rt_min").reset_index(drop=True)
    return out[[f for f in ann["feature"] if f in out.columns]], ann


def _feature_contaminants(table, ann, res: GCMSResult, cfg, groups):
    """Mark aligned features as contaminants (library name / spectrum / blank runs);
    with action='remove' drop them from the table."""
    from .contaminants import blank_contaminants, classify_name
    cat = {}
    for f in ann["feature"]:
        c = classify_name(str(f).split(" #")[0], cfg.user_names)
        if c and c in cfg.categories:
            cat[f] = c
    # features whose member peaks were flagged in the runs (spectral signature)
    for sid, idf in res.identifications.items():
        if "contaminant" not in idf:
            continue
        for name, cc in zip(idf["name"], idf["contaminant"]):
            if cc and name in set(ann["feature"]):
                cat.setdefault(name, cc)
    if "blank" in cfg.categories and groups is not None:
        for f in blank_contaminants(table, groups, cfg):
            cat.setdefault(f, "blank")
    ann = ann.assign(contaminant=[cat.get(f, "") for f in ann["feature"]])
    removed = ann[ann["contaminant"] != ""]
    if cfg.action == "remove" and len(removed):
        table = table.drop(columns=[c for c in removed["feature"] if c in table.columns])
        ann = ann[ann["contaminant"] == ""]
    return table, ann.reset_index(drop=True), removed.reset_index(drop=True)


# --------------------------------------------------------------------- simulation (tests / demos)
def simulate_run(entries, rts_s, amounts, run_s: float = 900.0, scan_hz: float = 5.0, width_s: float = 1.2,
                 noise: float = 30.0, baseline: float = 500.0, mz_range=(40, 600), seed: int = 0,
                 sample_id="sim") -> Chromatogram:
    """Synthetic EI chromatogram: Gaussian elution profiles of library spectra."""
    rng = np.random.default_rng(seed)
    rt = np.arange(0, run_s, 1 / scan_hz)
    masses = np.arange(mz_range[0], mz_range[1] + 1)
    M = np.zeros((rt.size, masses.size))
    for e, t0, a in zip(entries, rts_s, amounts):
        prof = np.exp(-0.5 * ((rt - t0) / (width_s / 2.355)) ** 2)
        spec = np.zeros(masses.size)
        k = np.round(e.mz).astype(int) - mz_range[0]
        ok = (k >= 0) & (k < masses.size)
        spec[k[ok]] = e.intensity[ok] / e.intensity.max()
        M += a * prof[:, None] * spec[None, :]
    M += baseline * (1 + 0.5 * rt / run_s)[:, None] / masses.size * 20
    M += np.abs(rng.normal(0, noise, M.shape))
    mzs, its = [], []
    for row in M:
        keep = row > 3 * noise
        mzs.append(masses[keep].astype(float))
        its.append(row[keep])
    return Chromatogram(rt, mzs, its, sample_id=sample_id, params={"format": "simulated"})
