"""Command line interface: ``nmrmetab <command> ...`` (``nmrmetab -h`` for help)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__

log = logging.getLogger("nmrmetab")


def _progress(i, n, msg):
    print(f"  [{i}/{n}] {msg}", file=sys.stderr)


def _load_cfg(path):
    from .core.pipeline import PipelineConfig
    return PipelineConfig.from_json(path) if path else PipelineConfig()


def _paths_from_args(args) -> tuple[list[str], list[str] | None]:
    from .core.io import find_experiments
    if getattr(args, "list", None):
        t = pd.read_csv(args.list)
        ids = list(t["sample_id"]) if "sample_id" in t else None
        return list(t["path"]), ids
    if getattr(args, "root", None):
        exps = pd.DataFrame(find_experiments(args.root, include_2d=False))
        if exps.empty:
            raise SystemExit(f"no experiments under {args.root}")
        if args.experiment:
            exps = exps[exps["experiment"].isin(args.experiment.split(","))]
        return list(exps["path"]), list(exps["sample_id"])
    return list(args.paths), None


def _save_fig(fig, path):
    fig.savefig(path, dpi=150)
    print(f"  wrote {path}")


def _select_library(args):
    """Bundled + user libraries filtered by --organism / --panel / --solvent."""
    from .library import load_all_libraries
    extra = [args.library] if getattr(args, "library", None) else None
    lib = load_all_libraries(extra=extra)
    solvent = getattr(args, "solvent", "aqueous")
    return lib.filter(dedupe=True, organism=getattr(args, "organism", None) or None,
                      panel=getattr(args, "panel", None) or None,
                      solvent=None if solvent == "any" else solvent,
                      ecoli_only=getattr(args, "ecoli_only", False))


# ----------------------------------------------------------------- commands
def cmd_scan(args):
    from .core.io import find_experiments
    df = pd.DataFrame(find_experiments(args.root))
    if df.empty:
        print("no experiments found")
        return 1
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df)} experiments to {args.out}")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(df[["sample_id", "experiment", "pulprog", "ndim", "ns", "has_pdata", "path"]].to_string())
    return 0


def cmd_info(args):
    from .core.io import read
    s = read(args.path, processed=args.processed)
    print(repr(s))
    for k, v in s.params.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: " + ", ".join(f"{a}={b}" for a, b in v.items()))
    return 0


def cmd_config(args):
    from .core.pipeline import PipelineConfig
    txt = PipelineConfig().to_json(args.out)
    print(txt if not args.out else f"wrote {args.out}")
    return 0


def cmd_process(args):
    from .core import export
    from .core.pipeline import load_and_process
    cfg = _load_cfg(args.config)
    paths, ids = _paths_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spectra = load_and_process(paths, cfg.processing, _progress, ids)
    for s in spectra:
        for fmt in args.format.split(","):
            if fmt == "csv":
                export.spectrum_to_csv(s, out / f"{s.sample_id}.csv")
            elif fmt == "jcamp":
                export.spectrum_to_jcamp(s, out / f"{s.sample_id}.jdx")
            elif fmt == "npz":
                export.spectrum_to_npz(s, out / f"{s.sample_id}.npz")
    if args.plot:
        from . import viz
        _save_fig(viz.spectra(spectra, region=(0.5, 9.5), mode="stack"), out / "spectra.png")
    (out / "processing_history.json").write_text(json.dumps(
        {s.sample_id: s.history for s in spectra}, indent=1, default=str))
    print(f"processed {len(spectra)} spectra -> {out}")
    return 0


def cmd_batch(args):
    from . import viz
    from .core import export
    from .core.binning import bin_spectra
    from .core.pipeline import build_dataset, load_and_process
    cfg = _load_cfg(args.config)
    paths, ids = _paths_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = None
    if args.groups:
        meta = pd.read_csv(args.groups).set_index("sample_id")
    spectra = load_and_process(paths, cfg.processing, _progress, ids)
    ds = build_dataset(spectra, cfg.dataset, meta)
    table, bins = bin_spectra(ds, cfg.dataset.binning, width=cfg.dataset.bin_width,
                              slack=cfg.dataset.bin_slack)
    export.dataset_to_csv(ds, out / "spectra_matrix.csv")
    export.table_to_file(table, out / "binned_table.csv")
    bins.to_csv(out / "bins.csv", index=False)
    if "group" in ds.meta:
        export.to_metaboanalyst(table, ds.meta["group"], out / "metaboanalyst.csv")
    cfg.to_json(out / "config_used.json")
    _save_fig(viz.spectra(ds, region=(0.5, 9.5)), out / "dataset_overlay.png")
    print(f"dataset: {ds.n_samples} samples x {ds.ppm.size} points; {table.shape[1]} bins -> {out}")
    return 0


def cmd_peaks(args):
    from .core.io import read
    from .core.peaks import multiplet_table, pick_peaks
    from .core.pipeline import process_spectrum
    cfg = _load_cfg(args.config)
    s = process_spectrum(read(args.path), cfg.processing)
    pk = pick_peaks(s, threshold_mode=args.mode, threshold=args.threshold,
                    exclude=[(4.4, 5.2)] if not args.keep_water else None)
    if args.out:
        pk.to_csv(args.out, index=False)
        multiplet_table(pk, sf=s.sf).to_csv(Path(args.out).with_name(Path(args.out).stem + "_multiplets.csv"), index=False)
    print(pk.head(args.show).to_string())
    print(f"{len(pk)} peaks (noise SD {pk.attrs.get('noise_sd', float('nan')):.4g})")
    return 0


def cmd_identify(args):
    from . import viz
    from .core.io import read
    from .core.pipeline import process_spectrum
    from .identify import identify
    from .library import Library, load_default_library
    cfg = _load_cfg(args.config)
    if args.reference:
        cfg.processing.reference_compound = args.reference
    s = process_spectrum(read(args.path), cfg.processing)
    lib = _select_library(args)
    ref = {"ppm": 0.0, "nH": args.ref_protons, "conc_mM": args.ref_mM} if args.ref_mM else None
    res = identify(s, lib, methods=tuple(args.methods.split(",")), ecoli_only=args.ecoli_only,
                   prefiltered=True,
                   reference=ref, candidates_top=args.candidates,
                   match_kw={"info_base": args.singlet_penalty, "tol_scale": args.tolerance_scale},
                   profile_kw={"tol_scale": args.tolerance_scale})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in ("match", "profile", "consensus", "peaks"):
        if k in res and isinstance(res[k], pd.DataFrame):
            res[k].to_csv(out / f"{s.sample_id}_{k}.csv", index=False)
    if "profile_result" in res:
        _save_fig(viz.profiling_fit(res["profile_result"], top=12, region=(0.5, 4.5)),
                  out / f"{s.sample_id}_fit_aliphatic.png")
        _save_fig(viz.profiling_fit(res["profile_result"], top=12, region=(5.0, 9.5)),
                  out / f"{s.sample_id}_fit_aromatic.png")
    cons = res["consensus"]
    keep = cons[cons["confidence"] >= args.min_confidence]
    high = cons[cons["confidence"] >= max(args.min_confidence, 0.8)].head(15)
    if len(high):
        lab = viz.labelled_spectrum(s, high, lib, res.get("profile_result"), title=s.sample_id)
        _save_fig(lab, out / f"{s.sample_id}_identified_labelled.png")
    cols = [c for c in ("compound", "confidence", "category", "msi_level", "conc_mM",
                        "match_confidence", "profile_confidence") if c in keep]
    print(keep[cols].head(args.show).to_string())
    return 0


def cmd_quantify(args):
    from .core.pipeline import load_and_process
    from .library import load_default_library
    from .quantify import integrate_regions, profile_dataset
    cfg = _load_cfg(args.config)
    paths, ids = _paths_from_args(args)
    spectra = load_and_process(paths, cfg.processing, _progress, ids)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.regions:
        reg = pd.read_csv(args.regions)
        regions = [(r.lo, r.hi, getattr(r, "label", f"{r.lo}-{r.hi}")) for r in reg.itertuples()]
        tbl = integrate_regions(spectra, regions)
        if args.ref_mM and "nH" in reg:
            ref = integrate_regions(spectra, [(-0.03, 0.03, "ref")])["ref"]
            for r in reg.itertuples():
                lab = getattr(r, "label", f"{r.lo}-{r.hi}")
                tbl[f"{lab}_mM"] = (tbl[lab] / r.nH) / (ref / args.ref_protons) * args.ref_mM
        tbl.to_csv(out / "integrals.csv")
        print(tbl.to_string())
    else:
        ref = {"ppm": 0.0, "nH": args.ref_protons, "conc_mM": args.ref_mM} if args.ref_mM else None
        conc, conf = profile_dataset(spectra, load_default_library(), reference=ref,
                                     ecoli_only=args.ecoli_only, progress=_progress)
        conc.to_csv(out / "concentrations.csv")
        conf.to_csv(out / "confidences.csv")
        print(conc.round(4).T.head(40).to_string())
    return 0


def cmd_stats(args):
    from . import stats as st
    from . import viz
    from .core.normalization import normalize, scale, transform
    table = pd.read_csv(args.table, index_col=0)
    meta = pd.read_csv(args.groups).set_index("sample_id") if args.groups else None
    if "Label" in table.columns and meta is None:
        groups = table.pop("Label").astype(str)
    else:
        groups = meta[args.group_col].reindex(table.index).astype(str)
    table = table.select_dtypes("number")
    table = table.loc[groups.notna()]
    if args.normalize != "none":
        table = normalize(table, args.normalize)
    tt = transform(table, args.transform)
    X = scale(tt, args.scaling)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    levels = sorted(groups.unique())
    a, b = (args.a or levels[0]), (args.b or (levels[1] if len(levels) > 1 else levels[0]))
    if len(levels) >= 2:
        uni = st.two_group(table, groups, a, b, args.test, args.correction)
        uni.to_csv(out / f"univariate_{b}_vs_{a}.csv")
        _save_fig(viz.volcano(uni, args.fc, args.alpha, title=f"{b} vs {a}"), out / "volcano.png")
    if len(levels) > 2:
        st.multi_group(table, groups, "anova" if args.test in ("welch", "student") else "kruskal",
                       args.correction).to_csv(out / "multigroup.csv")
    p = st.pca(X)
    p.scores.to_csv(out / "pca_scores.csv")
    p.loadings.to_csv(out / "pca_loadings.csv")
    _save_fig(viz.scores(p.scores, groups, explained=p.explained, title="PCA"), out / "pca.png")
    if len(levels) >= 2:
        pl = st.plsda(X, groups, n_components=args.components, n_permutations=args.permutations)
        pl.vip.to_csv(out / "plsda_vip.csv")
        _save_fig(viz.scores(pl.scores, groups, "t1", "t2" if pl.n_components > 1 else "t1",
                             title=f"PLS-DA  R2Y={pl.r2y:.2f}  Q2={pl.q2:.2f}"), out / "plsda.png")
        _save_fig(viz.bar_ranking(pl.vip, threshold=1.0, title="PLS-DA VIP"), out / "vip.png")
        if pl.permutation:
            _save_fig(viz.permutation_plot(pl.permutation, pl.q2, pl.r2y), out / "permutation.png")
        print(f"PLS-DA: R2X={pl.r2x:.3f} R2Y={pl.r2y:.3f} Q2={pl.q2:.3f} CV-accuracy={pl.accuracy_cv:.2f}"
              + (f" p(Q2)={pl.permutation['p_q2']:.3f}" if pl.permutation else ""))
        sub = groups.isin([a, b])
        if sub.sum() >= 4:
            op = st.oplsda(X[sub], groups[sub])
            pd.DataFrame({"p_pred": op.p_pred, "p_corr": op.p_corr, "VIP": op.vip}).to_csv(out / "oplsda.csv")
            _save_fig(viz.splot(op), out / "splot.png")
            print(f"OPLS-DA ({b} vs {a}): R2Y={op.r2y:.3f} Q2={op.q2:.3f}")
    _save_fig(viz.heatmap(tt, groups, top=args.heatmap_top), out / "heatmap.png")
    print(f"PCA explained: {np.round(p.explained[:5] * 100, 1)} %  -> {out}")
    return 0


def cmd_2d(args):
    from . import viz
    from .core.io import read
    from .core.process2d import pick_peaks_2d, process_2d
    from .identify import match_hsqc, match_tocsy
    from .identify.twod import library_hsqc_overlay
    from .library import load_default_library
    s = read(args.path, processed=args.processed)
    if s.domain == "time":
        s = process_2d(s)
    pk = pick_peaks_2d(s, threshold_snr=args.threshold, mode="magnitude" if args.magnitude else "real")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pk.to_csv(out / f"{s.sample_id}_{s.experiment_type}_peaks.csv", index=False)
    lib = _select_library(args)
    exp = s.experiment_type
    if exp in ("HSQC", "HMQC"):
        res = match_hsqc(pk, lib, edited="ed" in str(s.params.get("pulprog", "")),
                         auto_reference=not args.no_auto_reference)
        if not res.empty:
            print(f"axis offset applied: 1H {res.attrs['offset_h']:+.3f} ppm, 13C {res.attrs['offset_c']:+.2f} ppm")
    elif exp in ("TOCSY", "COSY"):
        res = match_tocsy(pk, lib, kind="tocsy" if exp == "TOCSY" else "cosy")
    else:
        res = pd.DataFrame()
    res.to_csv(out / f"{s.sample_id}_{exp}_matches.csv", index=False)
    ov = library_hsqc_overlay(lib, list(res["compound_id"].head(10))) if exp == "HSQC" and not res.empty else None
    _save_fig(viz.spectrum_2d(s, peaks=pk, overlay=ov,
                              region_f2=(0.5, 9.5), region_f1=(0, 160) if exp == "HSQC" else (0.5, 9.5)),
              out / f"{s.sample_id}_{exp}.png")
    print(res.head(args.show).to_string() if not res.empty else "no matches")
    return 0


def cmd_library(args):
    from .library import Library, load_default_library
    from .library import load_all_libraries
    if args.lib_cmd == "build":
        from .library.bmrb import build_from_cache
        lib = build_from_cache(args.bmrb_cache, args.ecoli, _progress)
        lib.save(args.out)
        print(f"{len(lib)} compounds -> {args.out}")
    elif args.lib_cmd == "search":
        lib = load_default_library()
        for c in lib.search(args.name)[: args.show]:
            print(f"{c.id:12s} {c.name:40s} E.coli={c.ecoli!s:5s} clusters=" +
                  ", ".join(f"{cl.ppm:.3f}({cl.mult},{cl.nH:g}H)" for cl in c.visible_clusters()))
    elif args.lib_cmd == "info":
        lib = load_default_library()
        print(json.dumps(lib.meta, indent=1))
        sm = lib.summary()
        print(f"{len(sm)} compounds, {int(sm.ecoli.sum())} flagged E. coli metabolites")
    elif args.lib_cmd == "export":
        load_default_library().to_peak_table().to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    elif args.lib_cmd == "fetch-organism":
        from .library.online import ORGANISMS, annotate_organisms
        orgs = list(ORGANISMS) if args.codes == ["all"] else args.codes
        counts = annotate_organisms(load_all_libraries(organisms=False), orgs, _progress)
        for k, v in counts.items():
            print(f"{k:5s} {ORGANISMS.get(k, ''):45s} {v} library compounds")
    elif args.lib_cmd == "organisms":
        from .library.online import ORGANISMS
        for k, v in ORGANISMS.items():
            print(f"{k:5s} {v}")
        print("(any other KEGG organism code also works)")
    elif args.lib_cmd == "panels":
        from .library.panels import PANELS
        for k, v in PANELS.items():
            print(f"{k}: {len(v)} metabolites")
    elif args.lib_cmd == "update-bmrb":
        from .library.bmrb import build_from_cache
        from .library.model import user_library_dir
        from .library.online import default_bmrb_cache, update_bmrb
        cache = args.cache or str(default_bmrb_cache())
        n = update_bmrb(cache, progress=_progress)
        lib = build_from_cache(cache)
        out = user_library_dir() / "bmrb_library.json.gz"
        lib.save(out)
        print(f"{n} new entries; {len(lib)} compounds -> {out}")
    elif args.lib_cmd == "import-hmdb":
        from .library.model import user_library_dir
        from .library.online import hmdb_names_from_library, import_hmdb_peaklists
        lib = import_hmdb_peaklists(args.path, hmdb_names_from_library(load_default_library()), _progress)
        out = user_library_dir() / "hmdb_peaklists.json.gz"
        lib.save(out)
        print(f"{len(lib)} HMDB compounds -> {out}")
    elif args.lib_cmd == "add-standard":
        from .core.io import read
        from .core.pipeline import process_spectrum
        from .library.inhouse import compound_from_spectrum
        s = process_spectrum(read(args.path), _load_cfg(args.config).processing)
        regions = [tuple(float(v) for v in r.split(":")) for r in args.regions.split(",")]
        c = compound_from_spectrum(s, args.name, regions)
        lib = Library.load(args.out) if Path(args.out).exists() else Library()
        lib.add(c)
        lib.save(args.out)
        print(f"added {c.name} ({len(c.clusters)} clusters) to {args.out}")
    return 0


def cmd_quick(args):
    """One-command batch analysis with a preset (default = recommended settings)."""
    from . import batch as B
    cfg = B.load_preset(args.preset) if args.preset else B.BatchConfig()
    if args.dss:
        cfg.identify.reference_conc_mM = args.dss
    if args.no_identify:
        cfg.identify.enabled = False
    if args.features:
        cfg.stats.features = args.features
    if args.theme:
        cfg.plots.theme = args.theme
    if args.formats:
        cfg.plots.formats = args.formats.split(",")
    paths, ids = _paths_from_args(args)
    if len(paths) < 2:
        raise SystemExit("need at least 2 samples")
    groups = None
    if args.groups:
        g = pd.read_csv(args.groups)
        groups = dict(zip(g["sample_id"].astype(str), g["group"].astype(str)))
    elif args.guess_groups:
        groups = B.guess_groups(ids or [Path(p).name for p in paths])
    res = B.run_batch(paths, ids, groups, cfg, progress=_progress)
    labels = json.loads(args.labels) if args.labels else None
    figs = B.batch_figures(res, labels=labels)
    out = B.save_batch(res, args.out, figs)
    print(res.summary())
    print(f"results -> {out}")
    return 0


def cmd_preset(args):
    from . import batch as B
    if args.action == "list":
        for n in B.list_presets():
            print(n)
        print(f"(folder: {B.PRESET_DIR})")
    elif args.action == "new":
        cfg = B.BatchConfig(name=args.name or "my-preset", description=args.description or "")
        print(f"saved {B.save_preset(cfg, args.out)}")
    elif args.action == "show":
        print(B.load_preset(args.name).to_json())
    elif args.action == "delete":
        print("deleted" if B.delete_preset(args.name) else "not found")
    return 0


def cmd_gcms(args):
    from . import gcms
    if args.action == "fetch":
        for key in (args.source or "fiehnlib").split(","):
            print(f"downloading {key} ...")
            print(f"  -> {gcms.fetch_library(key.strip(), progress=_progress)}")
        return 0
    if args.action == "import":
        for f in args.paths:
            print(gcms.import_hmdb_spectra(f) if args.hmdb else gcms.import_library(f))
        return 0
    if args.action == "libraries":
        files = gcms.library.library_files()
        for f in files:
            print(f.name)
        if not files:
            print("no GC-MS libraries; run: nmrmetab gcms fetch --source fiehnlib")
        print("sources:", ", ".join(f"{k} ({v['label']})" for k, v in gcms.SOURCES.items()))
        return 0
    files = []
    for p in args.paths:
        files += [str(f) for f in gcms.find_gcms_files(p)]
    if not files:
        raise SystemExit("no .cdf / .mzML / .mzXML files given")
    lib = gcms.load_gcms_libraries(extra=[args.library] if args.library else None)
    if not len(lib):
        print("warning: no spectral library - peaks will be unnamed (nmrmetab gcms fetch --source fiehnlib)")
    alk = pd.read_csv(args.alkanes) if args.alkanes else None
    gcfg = gcms.GCMSConfig(min_snr=args.snr, deconvolve=not args.no_deconvolution,
                           exclude_mz=[int(x) for x in args.exclude_mz.split(",")] if args.exclude_mz else [])
    mcfg = gcms.MatchConfig(min_match=args.min_match, include_predicted=args.predicted)
    res = gcms.analyse(files, lib, gcfg, mcfg, alkanes=alk, ri_system=args.ri_system,
                       normalisation=args.normalise, internal_standard=args.istd, progress=_progress,
                       identified_only=args.identified_only)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sid, df in res.identifications.items():
        df.to_csv(out / f"{sid}_peaks.csv", index=False)
        n = int((df.get("confidence", pd.Series(dtype=float)) >= 0.5).sum())
        print(f"  {sid}: {len(df)} peaks, {n} identified (confidence >= 0.5)")
    if res.table is not None:
        res.table.to_csv(out / "area_table.csv")
        res.aligned.to_csv(out / "features.csv", index=False)
    if args.plot:
        from . import viz
        first = next(iter(res.chromatograms.values()))
        idf = res.identifications[first.sample_id]
        _save_fig(viz.chromatogram(list(res.chromatograms.values())[:8], labels=idf[idf["confidence"] >= 0.5]),
                  out / "tic_labelled.png")
    for n in res.notes:
        print("note:", n)
    print(f"results -> {out}")
    return 0


def cmd_gui(args):
    from .gui.app import main as gui_main
    return gui_main()


# ----------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nmrmetab", description="NMR metabolomics toolkit")
    p.add_argument("--version", action="version", version=f"nmrmetab {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def inputs(sp):
        sp.add_argument("paths", nargs="*", help="experiment folders / files")
        sp.add_argument("--root", help="scan this folder recursively for experiments")
        sp.add_argument("--experiment", default="1H-1D,1H-WS,1H-NOESY1D,CPMG",
                        help="experiment types to include when using --root")
        sp.add_argument("--list", help="CSV with path[,sample_id] columns (e.g. from 'scan')")
        sp.add_argument("--config", help="pipeline config JSON (see 'config')")

    sp = sub.add_parser("scan", help="list NMR experiments below a folder")
    sp.add_argument("root"); sp.add_argument("--out")
    sp.set_defaults(func=cmd_scan)

    sp = sub.add_parser("info", help="show acquisition parameters")
    sp.add_argument("path"); sp.add_argument("--processed", action="store_true")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("config", help="write the default pipeline configuration")
    sp.add_argument("--out")
    sp.set_defaults(func=cmd_config)

    sp = sub.add_parser("process", help="process FIDs and export spectra")
    inputs(sp)
    sp.add_argument("--out", default="nmrmetab_out")
    sp.add_argument("--format", default="csv", help="csv,jcamp,npz")
    sp.add_argument("--plot", action="store_true")
    sp.set_defaults(func=cmd_process)

    sp = sub.add_parser("batch", help="process -> align -> normalise -> bin -> export matrix")
    inputs(sp)
    sp.add_argument("--groups", help="CSV sample_id,group[,...]")
    sp.add_argument("--out", default="nmrmetab_batch")
    sp.set_defaults(func=cmd_batch)

    sp = sub.add_parser("peaks", help="peak picking")
    sp.add_argument("path"); sp.add_argument("--config")
    sp.add_argument("--mode", default="snr", choices=["snr", "absolute", "relative"])
    sp.add_argument("--threshold", type=float, default=8.0)
    sp.add_argument("--keep-water", action="store_true")
    sp.add_argument("--out"); sp.add_argument("--show", type=int, default=30)
    sp.set_defaults(func=cmd_peaks)

    sp = sub.add_parser("identify", help="identify compounds in one spectrum")
    sp.add_argument("path"); sp.add_argument("--config")
    sp.add_argument("--methods", default="match,shape,profile")
    sp.add_argument("--library", help="extra library (.json.gz), e.g. in-house standards")
    sp.add_argument("--organism", help="KEGG organism code to restrict candidates (eco, hsa, sce, ath, ...)")
    sp.add_argument("--panel", help="sample-type panel ('urine', 'serum / plasma', ... see 'library panels')")
    sp.add_argument("--solvent", default="aqueous", help="aqueous (default) | any | DMSO | CDCl3")
    sp.add_argument("--ecoli-only", action="store_true")
    sp.add_argument("--ref-mM", type=float, help="internal standard concentration (DSS/TSP) in mM")
    sp.add_argument("--ref-protons", type=float, default=9.0)
    sp.add_argument("--candidates", type=int, default=120)
    sp.add_argument("--singlet-penalty", type=float, default=0.7,
                    help="0-0.95; lower favours compounds identified by a single singlet")
    sp.add_argument("--tolerance-scale", type=float, default=1.0, help="scale cluster shift tolerances")
    sp.add_argument("--reference", default=None,
                    help="re-reference before identification: DSS, TSP, alanine, lactate, glucose, formate, topspin")
    sp.add_argument("--min-confidence", type=float, default=0.5)
    sp.add_argument("--out", default="nmrmetab_identify"); sp.add_argument("--show", type=int, default=40)
    sp.set_defaults(func=cmd_identify)

    sp = sub.add_parser("quantify", help="integrate regions or profile all samples")
    inputs(sp)
    sp.add_argument("--regions", help="CSV lo,hi,label[,nH]; omit to run targeted profiling")
    sp.add_argument("--ref-mM", type=float); sp.add_argument("--ref-protons", type=float, default=9.0)
    sp.add_argument("--ecoli-only", action="store_true")
    sp.add_argument("--out", default="nmrmetab_quant")
    sp.set_defaults(func=cmd_quantify)

    sp = sub.add_parser("stats", help="univariate + multivariate statistics on a table")
    sp.add_argument("table", help="CSV samples x features (first column = sample id)")
    sp.add_argument("--groups", help="CSV sample_id,group,...")
    sp.add_argument("--group-col", default="group")
    sp.add_argument("--a"); sp.add_argument("--b")
    sp.add_argument("--test", default="welch", choices=["welch", "student", "mannwhitney", "paired", "wilcoxon"])
    sp.add_argument("--correction", default="fdr_bh", choices=["fdr_bh", "fdr_by", "bonferroni", "holm", "none"])
    sp.add_argument("--normalize", default="none")
    sp.add_argument("--transform", default="log2")
    sp.add_argument("--scaling", default="pareto")
    sp.add_argument("--components", type=int, default=2)
    sp.add_argument("--permutations", type=int, default=100)
    sp.add_argument("--fc", type=float, default=1.0, help="|log2 FC| threshold")
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--heatmap-top", type=int, default=50)
    sp.add_argument("--out", default="nmrmetab_stats")
    sp.set_defaults(func=cmd_stats)

    sp = sub.add_parser("2d", help="process a 2D spectrum, pick peaks, match HSQC/TOCSY/COSY")
    sp.add_argument("path"); sp.add_argument("--processed", action="store_true")
    sp.add_argument("--threshold", type=float, default=8.0)
    sp.add_argument("--ecoli-only", action="store_true")
    sp.add_argument("--organism"); sp.add_argument("--panel")
    sp.add_argument("--magnitude", action="store_true", help="phase-insensitive peak picking")
    sp.add_argument("--no-auto-reference", action="store_true", help="do not auto-correct 1H/13C axis offsets")
    sp.add_argument("--solvent", default="aqueous")
    sp.add_argument("--out", default="nmrmetab_2d"); sp.add_argument("--show", type=int, default=30)
    sp.set_defaults(func=cmd_2d)

    sp = sub.add_parser("library", help="reference library tools")
    ls = sp.add_subparsers(dest="lib_cmd", required=True)
    b = ls.add_parser("build"); b.add_argument("--bmrb-cache", required=True)
    b.add_argument("--ecoli"); b.add_argument("--out", required=True)
    s_ = ls.add_parser("search"); s_.add_argument("name"); s_.add_argument("--show", type=int, default=10)
    ls.add_parser("info")
    e = ls.add_parser("export"); e.add_argument("--out", required=True)
    f = ls.add_parser("fetch-organism", help="tag compounds by organism metabolism (KEGG), e.g. eco hsa sce | all")
    f.add_argument("codes", nargs="+")
    ls.add_parser("organisms", help="list common KEGG organism codes")
    ls.add_parser("panels", help="list sample-type panels")
    u = ls.add_parser("update-bmrb", help="download new BMRB metabolomics entries and rebuild")
    u.add_argument("--cache", help="BMRB cache folder (default ~/.nmrmetab/bmrb_cache)")
    h = ls.add_parser("import-hmdb", help="import HMDB NMR peak lists (zip or folder downloaded from hmdb.ca)")
    h.add_argument("path")
    a = ls.add_parser("add-standard", help="add an in-house standard from a measured spectrum")
    a.add_argument("path"); a.add_argument("--name", required=True)
    a.add_argument("--regions", required=True, help="lo:hi:nH,lo:hi:nH,...")
    a.add_argument("--out", required=True); a.add_argument("--config")
    sp.set_defaults(func=cmd_library)

    sp = sub.add_parser("quick", help="one-command batch: process, identify, quantify, statistics, graphs")
    inputs(sp)
    sp.add_argument("--groups", help="CSV sample_id,group")
    sp.add_argument("--guess-groups", action="store_true", help="groups from sample names (ctrl_1, ctrl_2 -> ctrl)")
    sp.add_argument("--preset", help="preset name or JSON file (see 'preset')")
    sp.add_argument("--dss", type=float, help="DSS concentration (mM) for absolute quantification")
    sp.add_argument("--no-identify", action="store_true", help="statistics on spectral bins only")
    sp.add_argument("--features", choices=["compounds", "bins"])
    sp.add_argument("--theme", help="graph theme, e.g. 'ggplot2 (grey panel)', theme_bw, minimal, dark")
    sp.add_argument("--formats", help="figure formats, e.g. png,pdf,svg")
    sp.add_argument("--labels", help='JSON {"pca": {"title": "...", "xlabel": "..."}, ...}')
    sp.add_argument("--out", default="nmrmetab_quick")
    sp.set_defaults(func=cmd_quick)

    sp = sub.add_parser("preset", help="list / create / show / delete saved batch presets")
    sp.add_argument("action", choices=["list", "new", "show", "delete"])
    sp.add_argument("name", nargs="?")
    sp.add_argument("--description")
    sp.add_argument("--out", help="write the new preset to this JSON file instead of the preset folder")
    sp.set_defaults(func=cmd_preset)

    sp = sub.add_parser("gcms", help="GC-MS: analyse runs, fetch/import EI libraries")
    sp.add_argument("action", choices=["analyse", "fetch", "import", "libraries"])
    sp.add_argument("paths", nargs="*", help="runs (.cdf/.mzML/.mzXML) or folders; MSP/zip files for import")
    sp.add_argument("--source", help="fetch: fiehnlib, mona-gcms, mona-volatile, mona-predicted, massbank")
    sp.add_argument("--hmdb", action="store_true", help="import: files are HMDB GC-MS spectra (zip of XML)")
    sp.add_argument("--library", help="extra MSP library file")
    sp.add_argument("--alkanes", help="CSV carbon,rt_min (or rt_s) for retention indices")
    sp.add_argument("--ri-system", default="kovats", choices=["kovats", "fiehn"])
    sp.add_argument("--snr", type=float, default=10.0)
    sp.add_argument("--min-match", type=int, default=600)
    sp.add_argument("--exclude-mz", help="e.g. 207,281")
    sp.add_argument("--no-deconvolution", action="store_true")
    sp.add_argument("--predicted", action="store_true", help="also match predicted library spectra")
    sp.add_argument("--normalise", default="none", choices=["none", "total", "internal_standard"])
    sp.add_argument("--istd", default="ribitol", help="internal standard name for --normalise internal_standard")
    sp.add_argument("--identified-only", action="store_true")
    sp.add_argument("--plot", action="store_true")
    sp.add_argument("--out", default="nmrmetab_gcms")
    sp.set_defaults(func=cmd_gcms)

    sp = sub.add_parser("gui", help="start the desktop application")
    sp.set_defaults(func=cmd_gui)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
