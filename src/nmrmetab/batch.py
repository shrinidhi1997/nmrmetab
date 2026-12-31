"""One-click batch analysis with saveable presets (no GUI code).

``run_batch`` takes a handful of spectra (2 or more), processes them with the
recommended defaults (or a saved preset), builds the aligned/normalised
dataset and binned table, identifies and quantifies metabolites in every
sample, and runs the statistics.  ``batch_figures`` turns the result into the
standard graphs (spectra overlay, per-compound boxplots, grouped bars, PCA,
volcano, heatmap) with editable titles / axis labels, and ``save_batch``
writes everything (CSV tables, figures, the preset used) to a folder.

Presets are JSON files; ``save_preset``/``load_preset``/``list_presets`` keep
them in ``~/.nmrmetab/presets`` unless a path is given.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .core.pipeline import DatasetConfig, ProcessingConfig

log = logging.getLogger("nmrmetab")

PRESET_DIR = Path.home() / ".nmrmetab" / "presets"

PLOTS = {  # figure key -> default title, x label, y label (shown in the label editor)
    "spectra": ("Processed spectra", "chemical shift (ppm)", "intensity"),
    "boxplots": ("Metabolite levels per group", "", ""),
    "bars": ("Mean ± SD per group", "", ""),
    "pca": ("PCA scores", "", ""),
    "volcano": ("Volcano plot", "log2 fold change", "-log10 p"),
    "heatmap": ("Heatmap (z-scores)", "", ""),
}


@dataclass
class IdentifySettings:
    enabled: bool = True
    methods: list = field(default_factory=lambda: ["match", "shape", "profile"])
    organism: str | None = None
    panel: str | None = None
    solvent: str | None = "aqueous"
    include_predicted: bool = True
    min_confidence: float = 0.5           # compound kept if reached in >= 1 sample
    candidates_top: int = 120
    reference_conc_mM: float = 0.0        # DSS/TSP concentration; 0 = relative units
    reference_nH: int = 9
    reference_ppm: float = 0.0


@dataclass
class StatsSettings:
    features: str = "compounds"           # compounds | bins
    group_a: str | None = None            # None = first two groups (natural order)
    group_b: str | None = None
    test: str = "welch"                   # welch | student | mannwhitney | paired
    correction: str = "fdr_bh"
    use_adjusted: bool = True
    fc_threshold: float = 1.0             # |log2 FC|
    p_threshold: float = 0.05
    log_transform: bool = True            # log2(x + c) before PCA / heatmap
    scaling: str = "auto"                 # auto (unit variance) | pareto | none
    n_boxplots: int = 12
    heatmap_top: int = 50


@dataclass
class PlotSettings:
    theme: str = "ggplot2 (grey panel)"
    palette: str = "ggplot2 (hue)"
    font_size: float = 10.0
    dpi: int = 300
    formats: list = field(default_factory=lambda: ["png"])
    region: list = field(default_factory=lambda: [0.5, 9.5])
    labels: dict = field(default_factory=dict)   # plot key -> {title, xlabel, ylabel}


@dataclass
class BatchConfig:
    name: str = "default"
    description: str = "Recommended defaults"
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    identify: IdentifySettings = field(default_factory=IdentifySettings)
    stats: StatsSettings = field(default_factory=StatsSettings)
    plots: PlotSettings = field(default_factory=PlotSettings)

    # ----------------------------------------------------------------- json
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path=None) -> str:
        txt = json.dumps(self.to_dict(), indent=2, default=str)
        if path:
            Path(path).write_text(txt, encoding="utf8")
        return txt

    @classmethod
    def from_dict(cls, d: dict) -> "BatchConfig":
        def sub(klass, key):
            allowed = klass.__dataclass_fields__
            return klass(**{k: v for k, v in (d.get(key) or {}).items() if k in allowed})
        return cls(name=d.get("name", "preset"), description=d.get("description", ""),
                   processing=sub(ProcessingConfig, "processing"), dataset=sub(DatasetConfig, "dataset"),
                   identify=sub(IdentifySettings, "identify"), stats=sub(StatsSettings, "stats"),
                   plots=sub(PlotSettings, "plots"))

    @classmethod
    def from_json(cls, src) -> "BatchConfig":
        p = Path(str(src))
        txt = p.read_text(encoding="utf8") if p.suffix.lower() == ".json" and p.exists() else str(src)
        return cls.from_dict(json.loads(txt))


# --------------------------------------------------------------------- presets
def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_ ." else "_" for c in name).strip() or "preset"


def save_preset(cfg: BatchConfig, path=None) -> Path:
    """Save to ``path`` or to ``~/.nmrmetab/presets/<name>.json``."""
    if path is None:
        PRESET_DIR.mkdir(parents=True, exist_ok=True)
        path = PRESET_DIR / f"{_safe(cfg.name)}.json"
    path = Path(path)
    cfg.to_json(path)
    return path


def load_preset(name_or_path) -> BatchConfig:
    p = Path(str(name_or_path))
    if not p.exists():
        p = PRESET_DIR / f"{_safe(str(name_or_path))}.json"
    if not p.exists():
        raise FileNotFoundError(f"preset not found: {name_or_path}")
    return BatchConfig.from_json(p)


def list_presets() -> list[str]:
    if not PRESET_DIR.exists():
        return []
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def delete_preset(name: str) -> bool:
    p = PRESET_DIR / f"{_safe(name)}.json"
    if p.exists():
        p.unlink()
        return True
    return False


# --------------------------------------------------------------------- result
@dataclass
class BatchResult:
    config: BatchConfig
    spectra: list
    groups: pd.Series
    dataset: object = None
    bins: pd.DataFrame | None = None
    bin_info: pd.DataFrame | None = None
    identifications: dict = field(default_factory=dict)
    concentrations: pd.DataFrame | None = None
    confidences: pd.DataFrame | None = None
    features: pd.DataFrame | None = None       # table used for the statistics
    feature_kind: str = "compounds"
    units: str = "a.u."
    univariate: pd.DataFrame | None = None
    anova: pd.DataFrame | None = None
    pca: object = None
    comparison: tuple | None = None
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"samples: {len(self.spectra)}  groups: "
                 + ", ".join(f"{g} (n={n})" for g, n in self.groups.value_counts().sort_index().items())]
        if self.features is not None:
            lines.append(f"features for statistics: {self.features.shape[1]} {self.feature_kind} ({self.units})")
        if self.univariate is not None and self.comparison:
            u = self.univariate
            pc = "p_adj" if self.config.stats.use_adjusted else "p_value"
            sig = u[(u[pc] <= self.config.stats.p_threshold)
                    & (u["log2_fc"].abs() >= self.config.stats.fc_threshold)]
            lines.append(f"{self.comparison[1]} vs {self.comparison[0]}: {len(sig)} significant "
                         f"({pc} <= {self.config.stats.p_threshold}, |log2FC| >= {self.config.stats.fc_threshold})")
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def _natural(v):
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def _library(cfg: IdentifySettings, library=None):
    from .library import load_all_libraries
    lib = library if library is not None else load_all_libraries()
    return lib.filter(dedupe=True, organism=cfg.organism or None, panel=cfg.panel or None,
                      solvent=cfg.solvent, include_predicted=cfg.include_predicted)


REFERENCE_NAMES = ("dss", "tsp", "trimethylsilylpropan", "trimethylsilyl propan", "tmsp", "dimethylsilapentane")


def _is_reference(name) -> bool:
    n = str(name).lower()
    return n in ("dss", "tsp", "tms") or any(k in n for k in REFERENCE_NAMES[2:])


def compound_tables(identifications: dict, min_confidence: float = 0.5):
    """(concentrations, confidences) samples x compounds from identify() outputs.
    Concentration = profiling conc_mM (or amplitude per proton); confidence =
    fused confidence. Compounds below ``min_confidence`` in every sample are dropped."""
    conc, conf = {}, {}
    for sid, r in identifications.items():
        prof = r.get("profile")
        cons = r.get("consensus")
        if prof is not None and not prof.empty:
            col = "conc_mM" if "conc_mM" in prof else "amplitude_per_H"
            conc[sid] = dict(zip(prof["compound"], prof[col]))
        if cons is not None and not cons.empty and "compound" in cons:
            conf[sid] = dict(zip(cons["compound"], cons["confidence"]))
    C = pd.DataFrame.from_dict(conc, orient="index").fillna(0.0)
    K = pd.DataFrame.from_dict(conf, orient="index").reindex(index=C.index if len(C) else None).fillna(0.0)
    if C.empty:
        return C, K
    K = K.reindex(columns=C.columns).fillna(0.0)
    keep = [c for c in K.columns[(K >= min_confidence).any()] if not _is_reference(c)]
    C, K = C[keep], K[keep]
    order = C.mean().sort_values(ascending=False).index
    return C[order], K[order]


def _transform(T: pd.DataFrame, st: StatsSettings) -> pd.DataFrame:
    X = T.astype(float).copy()
    X = X.loc[:, X.std(ddof=0) > 0]
    if st.log_transform:
        pos = X.values[X.values > 0]
        c = float(pos.min()) / 2 if pos.size else 1e-9
        X = np.log2(X.clip(lower=0) + c)
    X = X - X.mean()
    sd = X.std(ddof=1).replace(0, 1).fillna(1)
    if st.scaling == "auto":
        X = X / sd
    elif st.scaling == "pareto":
        X = X / np.sqrt(sd)
    return X


def run_batch(paths: list[str], sample_ids: list[str] | None = None, groups: dict | pd.Series | None = None,
              cfg: BatchConfig | None = None, library=None,
              progress: Callable[[int, int, str], None] | None = None,
              spectra: list | None = None) -> BatchResult:
    """Process -> dataset/bins -> identify + quantify -> statistics, all with ``cfg``.

    ``groups`` maps sample id -> group label; samples without a group are
    their own group.  Pass already processed ``spectra`` to skip processing."""
    from .core import io as nio
    from .core.binning import bin_spectra
    from .core.pipeline import build_dataset, process_spectrum
    from .stats import multivariate as mv
    from .stats import univariate as uv

    cfg = cfg or BatchConfig()
    ids = list(sample_ids) if sample_ids else None
    n = len(spectra) if spectra is not None else len(paths)
    steps = n * (2 if cfg.identify.enabled else 1) + 2

    def tick(i, msg):
        if progress:
            progress(min(i, steps), steps, msg)

    bad: list[str] = []
    if spectra is None:
        spectra = []
        for i, p in enumerate(paths):
            tick(i, f"processing {Path(p).name}")
            try:
                s = nio.read(p, processed=cfg.processing.use_processed, sample_id=ids[i] if ids else None)
                spectra.append(process_spectrum(s, cfg.processing))
            except Exception as exc:      # one unreadable file must not stop the batch
                from . import errorlog
                bad.append(f"{ids[i] if ids else Path(p).name}: {exc}")
                errorlog.record(exc, operation="NMR batch analysis", item=str(p))
        if not spectra:
            raise RuntimeError("none of the spectra could be processed: " + "; ".join(bad[:3]))
    sids = [s.sample_id for s in spectra]
    g = pd.Series(groups if groups is not None else {}, dtype=object).reindex(sids)
    g = g.where(g.notna() & (g.astype(str).str.strip() != "") & (g.astype(str) != "nan"), pd.Series(sids, sids))
    g = g.astype(str)
    res = BatchResult(config=cfg, spectra=spectra, groups=g)
    res.notes += [f"NOT PROCESSED - {b}" for b in bad]

    tick(n, "building dataset")
    meta = pd.DataFrame({"group": g})
    ds = build_dataset(spectra, cfg.dataset, meta)
    res.dataset = ds
    res.bins, res.bin_info = bin_spectra(ds, cfg.dataset.binning, width=cfg.dataset.bin_width,
                                         slack=cfg.dataset.bin_slack)

    if cfg.identify.enabled:
        from .identify import identify
        ic = cfg.identify
        lib = _library(ic, library)
        ref = None
        if ic.reference_conc_mM > 0:
            ref = {"ppm": ic.reference_ppm, "nH": ic.reference_nH, "conc_mM": ic.reference_conc_mM}
        for i, s in enumerate(spectra):
            tick(n + 1 + i, f"identifying {s.sample_id}")
            try:
                res.identifications[s.sample_id] = identify(s, lib, methods=tuple(ic.methods),
                                                            candidates_top=ic.candidates_top,
                                                            reference=ref, prefiltered=True)
            except Exception as exc:  # keep the batch going
                res.notes.append(f"identification failed for {s.sample_id}: {exc}")
                from . import errorlog
                errorlog.record(exc, operation="NMR identification", item=s.sample_id)
        res.concentrations, res.confidences = compound_tables(res.identifications, ic.min_confidence)
        res.units = "mM" if ref else "a.u. per proton"
        if "profile" not in ic.methods:
            res.notes.append("profiling disabled: no concentrations, statistics use spectral bins")

    tick(steps - 1, "statistics")
    st = cfg.stats
    use_comp = (st.features == "compounds" and res.concentrations is not None
                and res.concentrations.shape[1] >= 2)
    if st.features == "compounds" and not use_comp:
        res.notes.append("fewer than 2 quantified compounds - statistics use spectral bins")
    T = res.concentrations if use_comp else res.bins
    res.feature_kind = "compounds" if use_comp else "bins"
    if not use_comp:
        res.units = "normalised intensity"
    T = T.loc[[i for i in sids if i in T.index]]
    res.features = T
    levels = sorted(g.unique(), key=_natural)
    counts = g.value_counts()
    if len(levels) >= 2:
        a = st.group_a if st.group_a in levels else levels[0]
        b = st.group_b if (st.group_b in levels and st.group_b != a) else next(x for x in levels if x != a)
        res.comparison = (a, b)
        try:
            res.univariate = uv.two_group(T, g, a, b, test=st.test, correction=st.correction)
            if counts.get(a, 0) < 2 or counts.get(b, 0) < 2:
                res.notes.append(f"'{a}' or '{b}' has a single sample: p values need >= 2 replicates per "
                                 "group, only fold changes are shown")
        except Exception as exc:
            res.notes.append(f"two-group test failed: {exc}")
        if len(levels) > 2 and (counts >= 2).sum() >= 2:
            try:
                res.anova = uv.multi_group(T, g, correction=st.correction)
            except Exception as exc:
                res.notes.append(f"ANOVA failed: {exc}")
    else:
        res.notes.append("only one group: set a 'group' for each sample to get fold changes and volcano plots")
    if len(sids) >= 2 and T.shape[1] >= 2:
        X = _transform(T, st)
        if X.shape[1] >= 1:
            res.pca = mv.pca(X, n_components=min(5, len(sids) - 1))
    tick(steps, "done")
    return res


# --------------------------------------------------------------------- figures
def batch_figures(res: BatchResult, which=None, labels: dict | None = None) -> dict:
    """Build the standard figures. ``labels`` (or ``config.plots.labels``) maps a
    figure key to {title, xlabel, ylabel, fontsize}."""
    from . import viz
    pc = res.config.plots
    old = dict(viz.STYLE)
    viz.STYLE["theme"] = pc.theme if pc.theme in viz.THEMES else viz.STYLE["theme"]
    viz.STYLE["palette"] = pc.palette if pc.palette in viz.PALETTES else viz.STYLE["palette"]
    viz.STYLE["font_size"] = pc.font_size
    lab = {**pc.labels, **(labels or {})}
    which = list(which or PLOTS)
    figs = {}
    g = res.groups
    T = res.features
    unit = res.units
    st = res.config.stats
    try:
        if "spectra" in which and res.dataset is not None:
            figs["spectra"] = viz.spectra(res.dataset, region=tuple(pc.region), groups=g,
                                          title=PLOTS["spectra"][0])
        top = list(T.columns[: st.n_boxplots]) if T is not None and T.shape[1] else []
        if res.univariate is not None and T is not None and T.shape[1]:
            pcol = "p_adj" if st.use_adjusted else "p_value"
            u = res.univariate
            order = u.sort_values([pcol, "p_value"], na_position="last").index
            if u[pcol].notna().any():
                top = [c for c in order if c in T.columns][: st.n_boxplots]
            elif "log2_fc" in u:
                top = list(u["log2_fc"].abs().sort_values(ascending=False).index[: st.n_boxplots])
        if "boxplots" in which and top:
            figs["boxplots"] = viz.boxplot(T, g, top, ncols=4 if len(top) > 6 else 3, ylabel=unit)
        if "bars" in which and top:
            figs["bars"] = viz.group_bars(T, g, top[: max(st.n_boxplots, 12)], ylabel=unit,
                                          title=PLOTS["bars"][0])
        if "pca" in which and res.pca is not None:
            sc = res.pca.scores.copy()
            ex = list(res.pca.explained)
            if sc.shape[1] == 1:
                sc["PC2"] = 0.0
                ex.append(0.0)
            figs["pca"] = viz.scores(sc, g, "PC1", "PC2", explained=np.array(ex), labels=len(sc) <= 30,
                                     title=PLOTS["pca"][0])
        if "volcano" in which and res.univariate is not None:
            u = res.univariate
            pcol = "p_adj" if st.use_adjusted else "p_value"
            a, b = res.comparison
            if u[pcol].notna().any():
                figs["volcano"] = viz.volcano(u, st.fc_threshold, st.p_threshold, st.use_adjusted,
                                              title=f"{b} vs {a}")
            else:  # no replicates: fold-change ranking instead
                fc = u["log2_fc"].dropna()
                fc = fc.reindex(fc.abs().sort_values(ascending=False).index[:25])
                colors = {str(k): viz._c("up", 1) if v > 0 else viz._c("down", 0) for k, v in fc.items()}
                figs["volcano"] = viz.bar_ranking(fc, top=25, title=f"log2 fold change {b} vs {a} (no replicates)",
                                                  colors=colors)
        if "heatmap" in which and T is not None and T.shape[1] >= 2 and len(T) >= 2:
            X = _transform(T, StatsSettings(log_transform=st.log_transform, scaling="none"))
            figs["heatmap"] = viz.heatmap(X, groups=g, cluster=len(T) > 2, zscore=True, top=st.heatmap_top,
                                          title=PLOTS["heatmap"][0])
        for k, f in figs.items():
            viz.apply_labels(f, lab.get(k))
    finally:
        viz.STYLE.clear()
        viz.STYLE.update(old)
    return figs


def save_batch(res: BatchResult, out_dir, figs: dict | None = None) -> Path:
    """Write tables (CSV), figures and the preset used to ``out_dir``."""
    from .core.export import to_metaboanalyst
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pc = res.config.plots
    if res.bins is not None:
        res.bins.to_csv(out / "binned_table.csv")
        to_metaboanalyst(res.bins, res.groups, out / "metaboanalyst_bins.csv")
    for name in ("concentrations", "confidences", "univariate", "anova"):
        t = getattr(res, name)
        if t is not None and not t.empty:
            t.to_csv(out / f"{name}.csv")
    if res.pca is not None:
        res.pca.scores.to_csv(out / "pca_scores.csv")
        res.pca.loadings.to_csv(out / "pca_loadings.csv")
    idd = out / "identifications"
    for sid, r in res.identifications.items():
        idd.mkdir(exist_ok=True)
        if r.get("consensus") is not None and not r["consensus"].empty:
            r["consensus"].to_csv(idd / f"{sid}_identified.csv", index=False)
    figs = figs if figs is not None else batch_figures(res)
    for k, f in figs.items():
        for fmt in pc.formats or ["png"]:
            f.savefig(out / f"{k}.{fmt}", dpi=pc.dpi)
    res.groups.rename("group").to_csv(out / "groups.csv", index_label="sample_id")
    res.config.to_json(out / "preset_used.json")
    (out / "summary.txt").write_text(res.summary(), encoding="utf8")
    return out


def guess_groups(sample_ids) -> dict:
    """Group samples by name with the replicate number removed:
    ``ctrl_1, ctrl_2, trt-1`` -> ctrl, ctrl, trt. Returns {} if nothing groups."""
    import re
    out = {}
    for sid in sample_ids:
        s = str(sid)
        base = re.sub(r"(?i)[\s_\-.]*(rep|replicate|r|s|sample|n)?[\s_\-.]*\d+$", "", s).strip(" _-.")
        out[sid] = base or s
    return out if len(set(out.values())) < len(out) else {}


def run_batch_job(*args, ctl=None, **kw):
    """``run_batch`` for a separate process (see nmrmetab.procs)."""
    return run_batch(*args, progress=ctl.progress if ctl is not None else None, **kw)
