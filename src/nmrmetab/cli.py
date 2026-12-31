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
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # pre-treatment: QC drift / batch correction, filtering, imputation
    qc = None
    if meta is not None and args.qc_col in meta:
        qc = meta[args.qc_col].reindex(table.index).astype(str).str.lower().isin(
            [v.strip().lower() for v in args.qc_value.split(",")])
        qc = qc if qc.sum() >= 2 else None
    batch = meta[args.batch_col].reindex(table.index).astype(str) if (meta is not None and args.batch_col
                                                                         and args.batch_col in meta) else None
    if args.drift:
        if qc is None:
            raise SystemExit("--drift needs at least 2 QC samples (--qc-col / --qc-value)")
        order = (pd.to_numeric(meta[args.order_col].reindex(table.index)) if args.order_col in meta
                 else pd.Series(range(len(table)), index=table.index, dtype=float))
        table, rep = st.drift_correct(table, order, qc, batch)
        rep.to_csv(out / "qc_drift_rsd.csv")
        print(f"QC drift correction: median QC RSD {rep['qc_rsd_before'].median():.1f} % -> "
              f"{rep['qc_rsd_after'].median():.1f} %")
    if args.batch_correct != "none" and batch is not None:
        table = st.batch_correct(table, batch, args.batch_correct, reference_mask=qc)
    table, frep = st.filter_features(table, args.max_missing, qc, args.max_qc_rsd if qc is not None else 1e12)
    frep.to_csv(out / "feature_filter.csv")
    table = st.impute(table, args.impute)
    if args.impute == "none":
        table = table.fillna(0.0)
    if qc is not None:
        st.qc_summary(table, qc).to_csv(out / "qc_summary.csv")
        table, groups = table.loc[~qc.to_numpy()], groups.loc[~qc.to_numpy()]
    table = table.loc[:, table.std() > 0]
    if args.normalize != "none":
        table = normalize(table, args.normalize)
    tt = transform(table, args.transform)
    X = scale(tt, args.scaling)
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
    diag = st.pca_diagnostics(X, 2)
    diag.to_csv(out / "pca_outliers.csv")
    _save_fig(viz.influence_plot(diag, groups), out / "pca_outliers.png")
    if args.factor2 and meta is not None and args.factor2 in meta:
        design = pd.DataFrame({"group": groups, args.factor2: meta[args.factor2].reindex(X.index).astype(str)})
        r = st.asca(X, design, n_permutations=args.permutations)
        r.effects.to_csv(out / "asca_effects.csv", index=False)
        for eff in r.scores:
            safe = eff.replace(" ", "_")
            _save_fig(viz.asca_plot(r, eff, groups), out / f"asca_{safe}.png")
        print("ASCA:", "; ".join(f"{e} {s_:.1f} % p={p_:.3g}" for e, s_, p_ in
                                 r.effects[["effect", "SSQ_percent", "p_value"]].itertuples(index=False)))
    if args.network:
        net = st.correlation_network(tt, threshold=args.network, alpha=args.alpha)
        net.to_csv(out / "correlation_network.csv", index=False)
        _save_fig(viz.correlation_network(net), out / "correlation_network.png")
    if len(levels) >= 2:
        pw = st.power_analysis(tt, groups, a, b, args.alpha)
        pw.to_csv(out / "power_analysis.csv", index=False)
        _save_fig(viz.power_curve(pw), out / "power_analysis.png")
    if args.pathways and len(levels) >= 2:
        from .stats.enrichment import enrichment_from_results
        org = None if args.pathways.lower() in ("all", "any") else args.pathways
        try:
            for method in ("ora", "rank"):
                pwy, mapping = enrichment_from_results(uni, org, args.alpha, "p_adj", args.fc if method == "ora" else 0,
                                                       method=method)
                pwy.to_csv(out / f"pathways_{method}.csv", index=False)
                _save_fig(viz.enrichment_plot(pwy, title=f"KEGG pathways ({method})"), out / f"pathways_{method}.png")
            mapping.to_csv(out / "kegg_mapping.csv", index=False)
        except ValueError as exc:
            print(f"pathway enrichment skipped: {exc}")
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
    elif args.lib_cmd == "fetch-gissmo":
        from .library.online import install_gissmo
        n, out = install_gissmo(args.cache, progress=_progress)
        print(f"{n} compounds with exact spin systems -> {out}")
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
        if (args.source or "") == "all":
            for k, v in gcms.fetch_all(progress=_progress).items():
                print(f"  {k}: {v}")
        else:
            for key in (args.source or "fiehnlib").split(","):
                print(f"downloading {key} ...")
                print(f"  -> {gcms.fetch_library(key.strip(), progress=_progress)}")
        print("not downloadable by script (get them in a browser, then 'nmrmetab gcms import FILE.msp'):")
        for v in gcms.MANUAL_SOURCES.values():
            print(f"  - {v['label']}: {v['where']}")
        return 0
    if args.action == "import":
        for f in args.paths:
            print(gcms.import_hmdb_spectra(f) if args.hmdb else gcms.import_library(f))
        return 0
    if args.action == "convert":
        fmt = {"mzML": "mzML", "mzXML": "mzXML", "cdf": "netCDF (AIA)", "csv": "CSV (long)"}[args.to]
        files = []
        for p in args.paths:
            files += [str(f) for f in gcms.find_gcms_files(p)]
        if not files:
            raise SystemExit("no runs given (.raw, .d, .wiff, .cdf, .mzML, .mzXML)")
        done, failed = gcms.convert_runs(files, args.out, fmt, args.msconvert, args.centroid, progress=_progress)
        for d in done:
            print(f"  wrote {d}")
        for p, e in failed:
            print(f"  FAILED {p}: {e}")
        return 1 if failed and not done else 0
    if args.action == "libraries":
        files = gcms.library.library_files()
        for f in files:
            print(f.name)
        if not files:
            print("no GC-MS libraries; run: nmrmetab gcms fetch --source fiehnlib")
        print("sources:", ", ".join(f"{k} ({v['label']})" for k, v in gcms.SOURCES.items()))
        print("sample types:", "; ".join(gcms.GC_PANELS))
        print("data types:", ", ".join(gcms.DATA_TYPES))
        return 0
    files = []
    for p in args.paths:
        files += [str(f) for f in gcms.find_gcms_files(p)]
    if not files:
        raise SystemExit("no GC-MS runs given (.raw, .d, .wiff, .cdf, .mzML, .mzXML)")
    lib = gcms.load_gcms_libraries(extra=[args.library] if args.library else None)
    if not len(lib):
        print("warning: no spectral library - peaks will be unnamed (nmrmetab gcms fetch --source fiehnlib)")
    alk = pd.read_csv(args.alkanes) if args.alkanes else None
    gcfg = gcms.GCMSConfig(min_snr=args.snr, deconvolve=not args.no_deconvolution,
                           exclude_mz=[int(x) for x in args.exclude_mz.split(",")] if args.exclude_mz else [])
    mcfg = gcms.MatchConfig(min_match=args.min_match, include_predicted=args.predicted,
                            min_library_ions=5 if args.strict else 0, mw_check=args.strict)
    scope = gcms.LibraryScope(data_type=args.data_type, sample_type=args.sample_type, organism=args.organism,
                              mode=args.scope_mode, extra_names=(args.istd,) if args.istd else ())
    ccfg = None if args.contaminants == "off" else gcms.ContaminantConfig(
        action=args.contaminants, recover=not args.no_recover,
        user_names=tuple(x.strip() for x in (args.contaminant_names or "").split(",") if x.strip()),
        blank_group=args.blank_group)
    groups = None
    if args.groups:
        g = pd.read_csv(args.groups)
        groups = pd.Series(g.iloc[:, 1].astype(str).values, index=g.iloc[:, 0].astype(str))
    stds = pd.read_csv(args.standards) if args.standards else None
    ref = None
    if args.reference:
        if str(args.reference).lower().endswith(".json"):
            ref = gcms.Reference.load(args.reference)
        else:
            ref = gcms.Reference.from_fame37(gcms.detect_peaks(gcms.read_gcms(args.reference), gcfg))
        print(f"reference: {len(ref)} authentic standards ({', '.join(e['lipid'] or e['name'] for e in ref.entries)})")
        if args.save_reference:
            print(f"  saved {ref.save(args.save_reference)}")
    res = gcms.analyse(files, lib, gcfg, mcfg, reference=ref, alkanes=alk, ri_system=args.ri_system,
                       normalisation=args.normalise, internal_standard=args.istd, progress=_progress,
                       identified_only=args.identified_only, scope=scope, contaminants=ccfg, groups=groups,
                       alignment=args.align if not (stds is not None and args.align == "none") else "standards",
                       standards=stds, gap_fill=not args.no_gap_fill, merge_derivatives=args.merge_derivatives)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sid, df in res.identifications.items():
        df.to_csv(out / f"{sid}_peaks.csv", index=False)
        n = int((df.get("confidence", pd.Series(dtype=float)) >= 0.5).sum())
        print(f"  {sid}: {len(df)} peaks, {n} identified (confidence >= 0.5)")
    if res.table is not None:
        res.table.to_csv(out / "area_table.csv")
        res.aligned.to_csv(out / "features.csv", index=False)
    if res.contaminants is not None and len(res.contaminants):
        res.contaminants.to_csv(out / "contaminants.csv", index=False)
    if args.plot:
        from . import viz
        first = next(iter(res.chromatograms.values()))
        idf = res.identifications[first.sample_id]
        _save_fig(viz.chromatogram(list(res.chromatograms.values())[:8], labels=idf[idf["confidence"] >= 0.5]),
                  out / "tic_labelled.png")
        _save_fig(viz.stacked_chromatograms(list(res.chromatograms.values()), mode=args.stack, groups=groups),
                  out / f"tic_stacked_{args.stack}.png")
    for n in res.notes:
        print("note:", n)
    print(f"results -> {out}")
    return 0


def cmd_gui(args):
    from .gui.launch import main as gui_main
    return gui_main([sys.argv[0]])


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
    sp.add_argument("--impute", default="half-min", choices=["none", "half-min", "min", "median", "mean", "knn",
                                                               "zero"], help="missing (and zero) value imputation")
    sp.add_argument("--max-missing", type=float, default=0.5, help="drop features missing in more than this fraction")
    sp.add_argument("--qc-col", default="group", help="metadata column marking pooled-QC samples")
    sp.add_argument("--qc-value", default="QC", help="value(s) of --qc-col for QC samples (comma separated)")
    sp.add_argument("--max-qc-rsd", type=float, default=30.0, help="drop features with QC RSD above this (%%)")
    sp.add_argument("--drift", action="store_true", help="QC-based LOESS drift correction (needs QC samples)")
    sp.add_argument("--order-col", default="order", help="injection order column (default: table order)")
    sp.add_argument("--batch-col", default="batch", help="analytical batch column")
    sp.add_argument("--batch-correct", default="none", choices=["none", "median", "mean"])
    sp.add_argument("--factor2", help="second design factor (e.g. time) -> ASCA group x factor2")
    sp.add_argument("--network", type=float, default=0.0, metavar="R",
                    help="correlation network with |r| >= R (e.g. 0.7)")
    sp.add_argument("--pathways", metavar="ORG",
                    help="KEGG pathway enrichment for organism code (eco, hsa, sce ...; 'all' = all pathways)")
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
    g = ls.add_parser("fetch-gissmo", help="download the GISSMO spin systems (exact multiplets of ~600 BMRB compounds)")
    g.add_argument("--cache", help="folder for the downloaded files (default ~/.nmrmetab/gissmo_cache)")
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
    sp.add_argument("action", choices=["analyse", "fetch", "import", "libraries", "convert"])
    sp.add_argument("--to", default="mzML", choices=["mzML", "mzXML", "cdf", "csv"],
                    help="convert: output format (vendor raw needs ProteoWizard msconvert)")
    sp.add_argument("--msconvert", help="path to msconvert.exe (default: found automatically)")
    sp.add_argument("--centroid", action="store_true", help="convert: vendor peak picking")
    sp.add_argument("paths", nargs="*", help="runs (.cdf/.mzML/.mzXML) or folders; MSP/zip files for import")
    sp.add_argument("--source", help="fetch: all, fiehnlib, mona-gcms, mona-volatile, mona-gc-hrms, "
                                     "mona-predicted, massbank (comma separated)")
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
    sp.add_argument("--stack", default="offset", choices=["overlay", "offset", "ridge", "facet", "facet_grid"],
                    help="R-style layout of the stacked TIC figure (with --plot)")
    sp.add_argument("--data-type", default="any", choices=["any", "tms", "tbdms", "fame", "underivatised"],
                    help="derivatisation of the samples (library scope)")
    sp.add_argument("--sample-type", help="library scope by sample type, e.g. 'bacterial cells / extract'")
    sp.add_argument("--organism", help="KEGG organism code for the library scope, e.g. eco")
    sp.add_argument("--scope-mode", default="prefer", choices=["prefer", "restrict", "off"])
    sp.add_argument("--contaminants", default="flag", choices=["flag", "remove", "off"],
                    help="MSTFA artefacts, solvents, plasticisers, bleed, blank-run features")
    sp.add_argument("--contaminant-names", help="extra contaminant names, comma separated")
    sp.add_argument("--no-recover", action="store_true", help="do not search for peaks hidden under contaminants")
    sp.add_argument("--groups", help="CSV sample,group (blank runs in group 'blank')")
    sp.add_argument("--blank-group", default="blank")
    sp.add_argument("--align", default="none", choices=["none", "alkanes", "fames", "standards"],
                    help="retention-time alignment to markers present in every run")
    sp.add_argument("--standards", help="CSV name,rt_min of retention standards (implies --align standards)")
    sp.add_argument("--reference", help="authentic standards measured with the same GC method: a run of the 37-component "
                    "FAME mix (mzML / netCDF) or a saved reference (.json)")
    sp.add_argument("--save-reference", help="write the reference made from --reference RUN to this .json file")
    sp.add_argument("--strict", action="store_true", help="drop sparse library spectra and apply the MW check")
    sp.add_argument("--no-gap-fill", action="store_true", help="do not re-integrate missed features from raw data")
    sp.add_argument("--merge-derivatives", action="store_true",
                    help="sum derivative forms / isomers of one metabolite (e.g. glucose MeOX syn+anti)")
    sp.add_argument("--out", default="nmrmetab_gcms")
    sp.set_defaults(func=cmd_gcms)

    sp = sub.add_parser("repo", help="search and download published data (MetaboLights, Zenodo)")
    rs = sp.add_subparsers(dest="action", required=True)
    q = rs.add_parser("search", help='MetaboLights studies, e.g. "Escherichia coli" "GC-MS"')
    q.add_argument("words", nargs="+", help="all must match; quote phrases")
    q.add_argument("--limit", type=int, default=25)
    q = rs.add_parser("list", help="files, size and licence of a study")
    q.add_argument("ref", help="MTBLS123 or zenodo:123")
    q.add_argument("--match", nargs="*", help="file patterns, e.g. *.mzML")
    q = rs.add_parser("get", help="download files (resumes; writes SOURCES.csv with licence and origin)")
    q.add_argument("ref")
    q.add_argument("--match", nargs="*", help="file patterns, e.g. *.mzML s_*.txt (default: everything)")
    q.add_argument("--out", required=True)
    q.add_argument("--max-gb", type=float, default=2.0, help="refuse larger downloads (default 2)")
    sp.set_defaults(func=cmd_repo)

    sp = sub.add_parser("errors", help="show the error log (what failed, on which file, where in the code)")
    sp.add_argument("--last", type=int, default=20, help="number of errors (default 20)")
    sp.add_argument("--full", action="store_true", help="with tracebacks")
    sp.add_argument("--clear", action="store_true", help="delete the recorded errors")
    sp.set_defaults(func=cmd_errors)

    sp = sub.add_parser("gui", help="start the desktop application")
    sp.set_defaults(func=cmd_gui)
    return p


def cmd_repo(args):
    from . import repository as R
    if args.action == "search":
        for d in R.search(" AND ".join(f'"{w}"' for w in args.words), args.limit):
            print(f"{d['ref']:11s} {d['title'][:100]}  [{d['organism'][:50]}]")
        return 0
    ds = R.describe(args.ref)
    files = ds.select(args.match)
    size = sum(f.size for f in files)
    print(f"{ds.ref}: {ds.title}\nlicence: {ds.licence}   {ds.url}\n{len(files)} of {len(ds.files)} files, {size / 1e6:,.1f} MB")
    if args.action == "list":
        for f in files[:200]:
            print(f"  {f.size / 1e6:9.1f} MB  {f.name}")
        return 0
    if not files:
        print("no file matches the patterns")
        return 1
    if size > args.max_gb * 1e9:
        print(f"larger than --max-gb {args.max_gb}; choose files with --match or raise the limit")
        return 1
    res = R.download(ds, args.out, args.match, progress=lambda i, n, f: print(f"  [{i}/{n}] {f}"))
    for n, e in res["failed"].items():
        print(f"FAILED {n}: {e}")
    print(f"{len(res['files'])} files in {args.out}; origin and licence in {R.MANIFEST}")
    return 1 if res["failed"] else 0


def cmd_errors(args):
    from . import errorlog
    if args.clear:
        errorlog.clear()
        print("error log cleared")
        return 0
    recs = errorlog.read_records(limit=args.last)
    print(f"{errorlog.records_file()}: {len(recs)} shown (newest first)")
    if args.full:
        print(errorlog.report_text(recs))
    else:
        for r in recs:
            print(f"{r['time']}  {r['level']:7s} {r['type']}: {r['message'].splitlines()[0][:150] if r['message'] else ''}\n"
                  f"{'':21}during {r['operation'] or '-'}; file {r['item'] or '-'}\n{'':21}source {r['source'] or '-'}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    for h in logging.getLogger().handlers:          # the log file gets more detail than the screen
        h.setLevel(logging.INFO if args.verbose else logging.WARNING)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    from . import errorlog
    errorlog.install("cli")
    errorlog.set_activity("command: " + " ".join(str(a) for a in (argv if argv is not None else sys.argv[1:])[:2]))
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
