"""Matplotlib figure builders.

Every function returns a :class:`matplotlib.figure.Figure` created without
pyplot, so figures can be saved headless (CLI), embedded in the GUI, or shown
in notebooks. Pass ``fig=`` to draw into an existing figure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

PALETTES = {
    "default": ["#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#8e44ad", "#6c757d", "#c0392b",
                "#27ae60", "#d35400", "#2c3e50"],
    "colour-blind safe (Okabe-Ito)": ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9",
                                      "#F0E442", "#000000"],
    "tab10": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
              "#bcbd22", "#17becf"],
    "tab20": ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896",
              "#9467bd", "#c5b0d5", "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7",
              "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"],
    "Set1": ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#999999"],
    "Dark2": ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"],
    "pastel": ["#8dd3c7", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#bc80bd"],
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725", "#31688e", "#35b779", "#90d743"],
    "nature (muted)": ["#3C5488", "#E64B35", "#00A087", "#4DBBD5", "#F39B7F", "#8491B4", "#91D1C2",
                       "#DC0000", "#7E6148", "#B09C85"],
    "grayscale": ["#000000", "#555555", "#888888", "#aaaaaa", "#333333", "#777777", "#bbbbbb"],
}

# global style shared by every figure (changed from the GUI "Colours..." dialog)
STYLE = {"palette": "ggplot2 (hue)", "theme": "ggplot2 (grey panel)", "group_colors": {}, "cmap": "RdBu_r",
         "up": None, "down": None, "bar": None, "line": None, "font_size": 10}


# ----------------------------------------------------------------- R / ggplot2 colours
def _lch_to_hex(L, C, h):
    """CIE LCh(uv) -> sRGB hex (as used by R's hcl() / scales::hue_pal)."""
    hr = np.deg2rad(h)
    u, v = C * np.cos(hr), C * np.sin(hr)
    Xn, Yn, Zn = 95.047, 100.0, 108.883
    un, vn = 4 * Xn / (Xn + 15 * Yn + 3 * Zn), 9 * Yn / (Xn + 15 * Yn + 3 * Zn)
    Y = Yn * (((L + 16) / 116) ** 3 if L > 8 else L / 903.3)
    up, vp = u / (13 * L) + un, v / (13 * L) + vn
    X = Y * 9 * up / (4 * vp)
    Z = Y * (12 - 3 * up - 20 * vp) / (4 * vp)
    X, Y, Z = X / 100, Y / 100, Z / 100
    rgb = np.array([3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z,
                    -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
                    0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z])
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.abs(rgb) ** (1 / 2.4) - 0.055)
    r, g, b = (np.clip(rgb, 0, 1) * 255).round().astype(int)
    return f"#{r:02X}{g:02X}{b:02X}"


def hue_pal(n: int, h=(15, 375), c=100, l=65) -> list:
    """ggplot2's default discrete palette (scales::hue_pal) for ``n`` levels."""
    n = max(int(n), 1)
    if (h[1] - h[0]) % 360 < 1:
        h = (h[0], h[1] - 360 / n)
    hs = np.linspace(h[0], h[1], n) if n > 1 else [h[0]]
    return [_lch_to_hex(l, c, x % 360) for x in hs]


PALETTES = {"ggplot2 (hue)": hue_pal(8), **PALETTES,
            "R ggsci npg": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2",
                            "#DC0000", "#7E6148", "#B09C85"],
            "R ggsci lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A",
                               "#ADB6B6"],
            "R ggsci jco": ["#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700",
                            "#3B3B3B"],
            "RColorBrewer Paired": ["#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C",
                                    "#FDBF6F", "#FF7F00", "#CAB2D6", "#6A3D9A"],
            "vivid": ["#E58606", "#5D69B1", "#52BCA3", "#99C945", "#CC61B0", "#24796C", "#DAA51B",
                      "#2F8AC4", "#764E9F", "#ED645A"]}

# matplotlib rc settings for each look (applied to every figure this module builds)
_GG = {"axes.facecolor": "#EBEBEB", "axes.edgecolor": "white", "axes.grid": True, "axes.axisbelow": True,
       "grid.color": "white", "grid.linewidth": 1.0, "axes.labelcolor": "#333333", "xtick.color": "#4D4D4D",
       "ytick.color": "#4D4D4D", "axes.spines.top": False, "axes.spines.right": False,
       "legend.frameon": False, "figure.facecolor": "white", "axes.titleweight": "bold",
       "patch.edgecolor": "white"}
THEMES = {
    "ggplot2 (grey panel)": _GG,
    "theme_bw": {"axes.facecolor": "white", "axes.edgecolor": "#333333", "axes.grid": True,
                 "axes.axisbelow": True, "grid.color": "#E5E5E5", "legend.frameon": False,
                 "axes.titleweight": "bold"},
    "minimal": {"axes.facecolor": "white", "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E8E8E8",
                "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                "legend.frameon": False, "axes.titleweight": "bold"},
    "classic (white)": {},
    "pastel panel": {**_GG, "axes.facecolor": "#F3F6FB", "grid.color": "white"},
    "dark": {"axes.facecolor": "#22262E", "figure.facecolor": "#1B1E24", "axes.edgecolor": "#888888",
             "axes.labelcolor": "#E6E6E6", "xtick.color": "#CCCCCC", "ytick.color": "#CCCCCC",
             "text.color": "#E6E6E6", "axes.grid": True, "grid.color": "#3A3F4A", "legend.frameon": False,
             "savefig.facecolor": "#1B1E24"},
}


def set_theme(name: str):
    if name not in THEMES:
        raise KeyError(f"unknown theme {name!r}; choose from {list(THEMES)}")
    STYLE["theme"] = name


def _theme_rc() -> dict:
    from cycler import cycler
    rc = dict(THEMES.get(STYLE.get("theme"), {}))
    fs = float(STYLE.get("font_size") or 10)
    rc.update({"font.size": fs, "axes.titlesize": fs * 1.15, "axes.labelsize": fs, "legend.fontsize": fs * 0.85,
               "axes.prop_cycle": cycler(color=_pal())})
    return rc


def apply_labels(fig, spec):
    """Override title / axis labels of a figure: ``spec`` keys title, xlabel, ylabel,
    fontsize (empty or missing = keep what the figure builder wrote)."""
    if not spec:
        return fig
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>" and a.axison and a.has_data()]
    if not axes:
        return fig
    areas = [a.get_position().width * a.get_position().height for a in axes]
    big = axes[int(np.argmax(areas))]
    single = len(axes) == 1 or max(areas) > 1.8 * sorted(areas)[-2]
    targets = [big] if single else axes
    fs = spec.get("fontsize") or None
    for a in targets:
        if spec.get("xlabel"):
            a.set_xlabel(spec["xlabel"], fontsize=fs)
        if spec.get("ylabel"):
            a.set_ylabel(spec["ylabel"], fontsize=fs)
    if spec.get("title"):
        if single:
            big.set_title(spec["title"], fontsize=fs, fontweight="bold")
        else:
            fig.suptitle(spec["title"], fontsize=fs, fontweight="bold")
    return fig


def set_palette(name: str):
    if name not in PALETTES:
        raise KeyError(f"unknown palette {name!r}; choose from {list(PALETTES)}")
    STYLE["palette"] = name


def current_palette_name() -> str:
    return STYLE["palette"]


def set_group_color(group, color: str):
    STYLE["group_colors"][str(group)] = color


def _pal():
    return PALETTES.get(STYLE["palette"], PALETTES["ggplot2 (hue)"])


def _c(key, idx):
    return STYLE.get(key) or _pal()[idx % len(_pal())]


PALETTE = PALETTES["default"]  # backwards compatibility


def _fig(fig=None, size=(9, 5)):
    if fig is None:
        fig = Figure(figsize=size, layout="constrained")
    else:
        fig.clear()
    return fig


def _natural_key(k):
    try:
        return (0, float(k), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(k))


def _colors(labels):
    u = sorted(dict.fromkeys(map(str, labels)), key=_natural_key)
    pal = hue_pal(len(u)) if STYLE["palette"] == "ggplot2 (hue)" else _pal()
    return {k: STYLE["group_colors"].get(k, pal[i % len(pal)]) for i, k in enumerate(u)}


def _ppm_axis(ax):
    if not ax.xaxis_inverted():
        ax.invert_xaxis()
    ax.set_xlabel("chemical shift (ppm)")


# ----------------------------------------------------------------- spectra
def spectra(items, region=None, mode="overlay", offset=0.15, groups=None, fig=None,
            normalize=False, title=None, lw=0.7):
    """``items``: list of Spectrum1D, or a Dataset."""
    fig = _fig(fig)
    ax = fig.add_subplot(111)
    if hasattr(items, "X"):
        curves = [(sid, items.ppm, items.X[i]) for i, sid in enumerate(items.sample_ids)]
        if groups is None and "group" in items.meta:
            groups = items.meta["group"]
    else:
        curves = [(s.sample_id, s.ppm, np.real(s.data)) for s in items]
    cmap = _colors(groups.reindex([c[0] for c in curves]).values) if groups is not None else None
    ymax = 0
    for i, (sid, ppm, y) in enumerate(curves):
        m = np.ones(ppm.size, bool) if region is None else (ppm >= min(region)) & (ppm <= max(region))
        yy = y[m]
        if normalize and np.max(np.abs(yy)) > 0:
            yy = yy / np.max(np.abs(yy))
        ymax = max(ymax, float(np.max(np.abs(yy))) if yy.size else 0)
        shift = i * offset * (ymax if not normalize else 1) if mode == "stack" else 0
        color = cmap[str(groups.get(sid))] if cmap else None
        ax.plot(ppm[m], yy + shift, lw=lw, color=color, label=sid)
    _ppm_axis(ax)
    ax.set_ylabel("intensity")
    if title:
        ax.set_title(title)
    if len(curves) <= 12:
        ax.legend(fontsize=7, frameon=False)
    return fig


def profiling_fit(res, top: int = 10, region=None, fig=None, show_residual=True):
    fig = _fig(fig, (10, 6))
    ax = fig.add_subplot(111)
    ppm = res.ppm
    m = np.ones(ppm.size, bool) if region is None else (ppm >= min(region)) & (ppm <= max(region))
    ax.plot(ppm[m], res.data[m], color="k", lw=0.7, label="spectrum")
    ax.plot(ppm[m], res.model[m], color=_c("line", 1), lw=0.7, label="fit")
    tbl = res.table.head(top) if not res.table.empty else res.table
    for i, (_, r) in enumerate(tbl.iterrows()):
        curve = res.components.get(r["compound_id"])
        if curve is not None:
            ax.fill_between(ppm[m], 0, curve[m], alpha=0.35, color=_pal()[i % len(_pal())],
                            label=f"{r['compound']} ({r['confidence']:.2f})")
    if show_residual:
        span = np.max(res.data[m]) if m.any() else 1
        ax.plot(ppm[m], res.residual[m] - 0.15 * span, color="#6c757d", lw=0.5, label="residual")
    _ppm_axis(ax)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    return fig


def compound_overlay(s, compounds, field_mhz=None, linewidth_hz=1.2, region=None, scale=None, fig=None):
    from .library.simulate import compound_spectrum
    fig = _fig(fig)
    ax = fig.add_subplot(111)
    m = np.ones(s.ppm.size, bool) if region is None else s.region_mask(*region)
    y = np.real(s.data)
    ax.plot(s.ppm[m], y[m], "k", lw=0.7, label=s.sample_id)
    for i, c in enumerate(compounds):
        sim = compound_spectrum(s.ppm, c, field_mhz or s.sf, linewidth_hz)
        k = scale or (np.max(y[m]) / max(np.max(sim[m]), 1e-30) * 0.6)
        ax.plot(s.ppm[m], -sim[m] * k, lw=0.8, color=_pal()[i % len(_pal())], label=c.name)
    _ppm_axis(ax)
    ax.legend(fontsize=7, frameon=False)
    return fig


def spectrum_2d(s, levels=None, n_levels=12, peaks=None, overlay=None, region_f2=None,
                region_f1=None, fig=None, negative=True):
    from .core.process2d import contour_levels
    fig = _fig(fig, (8, 7))
    ax = fig.add_subplot(111)
    z = np.asarray(s.real, float)
    lv = levels if levels is not None else contour_levels(z, n_levels)
    ax.contour(s.ppm_f2, s.ppm_f1, z, levels=lv, colors=_pal()[0], linewidths=0.5)
    if negative:
        ax.contour(s.ppm_f2, s.ppm_f1, z, levels=-lv[::-1], colors=_pal()[1], linewidths=0.5)
    if peaks is not None and len(peaks):
        ax.plot(peaks["f2_ppm"], peaks["f1_ppm"], "k+", ms=5)
    if overlay is not None and len(overlay):
        for i, (name, g) in enumerate(overlay.groupby("compound")):
            ax.plot(g["h_ppm"], g["c_ppm"], "o", mfc="none", ms=8, color=_pal()[i % len(_pal())],
                    label=name)
        ax.legend(fontsize=7)
    if region_f2:
        ax.set_xlim(max(region_f2), min(region_f2))
    else:
        ax.invert_xaxis()
    if region_f1:
        ax.set_ylim(max(region_f1), min(region_f1))
    else:
        ax.invert_yaxis()
    f1n = s.params.get("f1", {}).get("nucleus", "F1")
    f2n = s.params.get("f2", {}).get("nucleus", "F2")
    ax.set_xlabel(f"{f2n} (ppm)")
    ax.set_ylabel(f"{f1n} (ppm)")
    ax.set_title(f"{s.sample_id} {s.experiment_type}")
    return fig


# ----------------------------------------------------------------- statistics
def scores(scores: pd.DataFrame, groups=None, x="PC1", y="PC2", explained=None, ellipse=True,
           labels=False, fig=None, title=None):
    from .stats.multivariate import confidence_ellipse
    fig = _fig(fig, (6.5, 5.5))
    ax = fig.add_subplot(111)
    g = (groups.reindex(scores.index).astype(str) if groups is not None
         else pd.Series("all", index=scores.index))
    cmap = _colors(g.values)
    for lv in sorted(g.unique(), key=_natural_key):
        sub = scores[g == lv]
        ax.scatter(sub[x], sub[y], s=40, color=cmap[lv], label=lv, edgecolor="white", lw=0.5)
        if ellipse and len(sub) >= 3:
            e = confidence_ellipse(sub[x], sub[y])
            if e.size:
                ax.plot(e[:, 0], e[:, 1], color=cmap[lv], lw=0.8, alpha=0.8)
        if labels:
            for sid, r in sub.iterrows():
                ax.annotate(str(sid), (r[x], r[y]), fontsize=6, alpha=0.8)
    ax.axhline(0, color="#999", lw=0.5)
    ax.axvline(0, color="#999", lw=0.5)
    xi = list(scores.columns).index(x)
    yi = list(scores.columns).index(y)
    ax.set_xlabel(f"{x}" + (f" ({explained[xi] * 100:.1f} %)" if explained is not None else ""))
    ax.set_ylabel(f"{y}" + (f" ({explained[yi] * 100:.1f} %)" if explained is not None else ""))
    ax.legend(fontsize=8, frameon=False)
    if title:
        ax.set_title(title)
    return fig


def loadings_spectrum(ppm, loading, color_by=None, fig=None, title="loadings", cmap="jet"):
    """Loadings (or STOCSY covariance) drawn as a spectrum coloured by |r|."""
    fig = _fig(fig, (10, 4))
    ax = fig.add_subplot(111)
    ppm = np.asarray(ppm, float)
    yv = np.asarray(loading, float)
    if color_by is None:
        ax.plot(ppm, yv, lw=0.7)
    else:
        pts = np.column_stack([ppm, yv]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=None)
        lc.set_array(np.abs(np.asarray(color_by, float))[:-1])
        lc.set_clim(0, 1)
        lc.set_linewidth(0.8)
        ax.add_collection(lc)
        ax.set_xlim(ppm.min(), ppm.max())
        ax.set_ylim(yv.min() * 1.05, yv.max() * 1.05)
        fig.colorbar(lc, ax=ax, label="|r|")
    _ppm_axis(ax)
    ax.set_title(title)
    return fig


def volcano(res: pd.DataFrame, fc_threshold=1.0, p_threshold=0.05, use_adjusted=True, top_labels=10,
            fig=None, title=None):
    fig = _fig(fig, (6.5, 5.5))
    ax = fig.add_subplot(111)
    pcol = "p_adj" if use_adjusted and "p_adj" in res else "p_value"
    x = res["log2_fc"].to_numpy(float)
    yv = -np.log10(res[pcol].clip(lower=1e-300).to_numpy(float))
    sig = (np.abs(x) >= fc_threshold) & (res[pcol].to_numpy(float) <= p_threshold)
    up, down = sig & (x > 0), sig & (x < 0)
    ax.scatter(x[~sig], yv[~sig], s=12, color="#bbb")
    ax.scatter(x[up], yv[up], s=18, color=_c("up", 1), label=f"up ({up.sum()})")
    ax.scatter(x[down], yv[down], s=18, color=_c("down", 0), label=f"down ({down.sum()})")
    ax.axhline(-np.log10(p_threshold), ls="--", color="#999", lw=0.7)
    for v in (fc_threshold, -fc_threshold):
        ax.axvline(v, ls="--", color="#999", lw=0.7)
    order = np.argsort(-yv * sig)[: top_labels]
    for i in order:
        if sig[i]:
            ax.annotate(str(res.index[i]), (x[i], yv[i]), fontsize=7)
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel(f"-log10 {'adjusted ' if pcol == 'p_adj' else ''}p")
    ax.legend(fontsize=8, frameon=False)
    if title:
        ax.set_title(title)
    return fig


def bar_ranking(series: pd.Series, top=25, fig=None, title="VIP", threshold=None, color=None,
                colors=None):
    fig = _fig(fig, (6.5, 0.25 * min(top, len(series)) + 1.5))
    ax = fig.add_subplot(111)
    s = series.sort_values(ascending=False).head(top)[::-1]
    if colors is None:
        colors = color or _c("bar", 0)
    elif isinstance(colors, dict):
        colors = [colors.get(str(i), color or _c("bar", 0)) for i in s.index]
    ax.barh([str(i) for i in s.index], s.values, color=colors)
    if threshold is not None:
        ax.axvline(threshold, ls="--", color=_c("line", 1), lw=0.8)
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=7)
    return fig


def heatmap(table: pd.DataFrame, groups=None, cluster=True, zscore=True, top=None, fig=None,
            title=None, cmap=None):
    from scipy.cluster import hierarchy as h
    T = table.copy()
    if top:
        T = T[T.var().sort_values(ascending=False).head(top).index]
    if zscore:
        T = (T - T.mean()) / T.std(ddof=1).replace(0, 1)
    fig = _fig(fig, (8, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 6], height_ratios=[1, 6])
    axh = fig.add_subplot(gs[1, 1])
    rows, cols = list(T.index), list(T.columns)
    if cluster and T.shape[0] > 2 and T.shape[1] > 2:
        lr = h.linkage(T.values, "average", metric="correlation" if T.shape[1] > 2 else "euclidean")
        lc = h.linkage(T.values.T, "average", metric="correlation")
        dr = h.dendrogram(lr, ax=fig.add_subplot(gs[1, 0]), orientation="left", no_labels=True,
                          color_threshold=0, above_threshold_color="#666")
        dc = h.dendrogram(lc, ax=fig.add_subplot(gs[0, 1]), no_labels=True, color_threshold=0,
                          above_threshold_color="#666")
        for a in fig.axes[1:]:
            a.axis("off")
        rows = [rows[i] for i in dr["leaves"]][::-1]
        cols = [cols[i] for i in dc["leaves"]]
    M = T.loc[rows, cols].values
    v = np.nanmax(np.abs(M)) if M.size else 1
    im = axh.imshow(M, aspect="auto", cmap=cmap or STYLE["cmap"], vmin=-v, vmax=v, interpolation="nearest")
    axh.set_yticks(range(len(rows)))
    labs = [f"{r} [{groups.get(r)}]" if groups is not None else str(r) for r in rows]
    axh.set_yticklabels(labs, fontsize=6)
    axh.set_xticks(range(len(cols)))
    axh.set_xticklabels([str(c) for c in cols], rotation=90, fontsize=6)
    fig.colorbar(im, ax=axh, shrink=0.6, label="z-score" if zscore else "value")
    if title:
        fig.suptitle(title)
    return fig


def boxplot(table: pd.DataFrame, groups, features, fig=None, ncols=3, points=True, ylabel=None):
    feats = list(features)
    n = len(feats)
    nr = int(np.ceil(n / ncols))
    fig = _fig(fig, (3.2 * min(n, ncols), 2.8 * nr))
    g = groups.reindex(table.index).astype(str)
    levels = sorted(dict.fromkeys(g), key=_natural_key)
    cmap = _colors(levels)
    rng = np.random.default_rng(0)
    for i, f in enumerate(feats):
        ax = fig.add_subplot(nr, min(n, ncols), i + 1)
        data = [table.loc[g == lv, f].to_numpy(float) for lv in levels]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": "#222222", "lw": 1.4},
                        whiskerprops={"color": "#555555"}, capprops={"color": "#555555"},
                        flierprops={"marker": ""})
        ax.set_xticks(range(1, len(levels) + 1), levels, rotation=30 if len(levels) > 3 else 0, fontsize=7)
        for patch, lv in zip(bp["boxes"], levels):
            patch.set_facecolor(cmap[lv]); patch.set_alpha(0.6); patch.set_edgecolor("#555555")
        if points:
            for k, (d, lv) in enumerate(zip(data, levels)):
                ax.scatter(k + 1 + rng.uniform(-0.13, 0.13, d.size), d, s=16, color=cmap[lv],
                           edgecolor="#222222", lw=0.5, zorder=3)
        ax.set_title(str(f), fontsize=8)
        if ylabel and i % min(n, ncols) == 0:
            ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    return fig


def group_bars(table: pd.DataFrame, groups, features, fig=None, ylabel="concentration", title=None):
    """Grouped bar chart (mean +/- SD per group) for several features."""
    feats = list(features)
    g = groups.reindex(table.index).astype(str)
    levels = sorted(dict.fromkeys(g), key=_natural_key)
    cmap = _colors(levels)
    fig = _fig(fig, (max(6.0, 0.35 * len(feats) * max(len(levels), 1) + 2), 4.5))
    ax = fig.add_subplot(111)
    w = 0.8 / max(len(levels), 1)
    x = np.arange(len(feats))
    for k, lv in enumerate(levels):
        sub = table.loc[g == lv, feats]
        sd = sub.std(ddof=1).fillna(0).values if len(sub) > 1 else None
        ax.bar(x + (k - (len(levels) - 1) / 2) * w, sub.mean().values, w, yerr=sd,
               color=cmap[lv], label=lv, capsize=2, edgecolor="white", lw=0.5)
    ax.set_xticks(x, [str(f) for f in feats], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return fig


def splot(opls, fig=None, top_labels=10):
    fig = _fig(fig, (6.5, 5.5))
    ax = fig.add_subplot(111)
    x, yv = opls.p_pred.values, opls.p_corr.values
    ax.scatter(x, yv, s=10, c=np.abs(yv), cmap="viridis")
    for i in np.argsort(-np.abs(x * yv))[:top_labels]:
        ax.annotate(str(opls.p_pred.index[i]), (x[i], yv[i]), fontsize=7)
    ax.set_xlabel("p[1] (covariance)")
    ax.set_ylabel("p(corr)[1]")
    ax.set_title("S-plot")
    return fig


def permutation_plot(perm: dict, q2: float, r2y: float, fig=None):
    fig = _fig(fig, (6, 4))
    ax = fig.add_subplot(111)
    ax.hist(perm["q2_perm"], bins=30, alpha=0.6, label="Q2 permuted", color=_pal()[0])
    ax.hist(perm["r2y_perm"], bins=30, alpha=0.6, label="R2Y permuted", color=_pal()[2])
    ax.axvline(q2, color=_pal()[0], lw=2, label=f"Q2 = {q2:.2f} (p={perm['p_q2']:.3f})")
    ax.axvline(r2y, color=_pal()[2], lw=2, label=f"R2Y = {r2y:.2f} (p={perm['p_r2y']:.3f})")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("permutation test")
    return fig


def roc_plot(roc_res: dict, fig=None, title=None):
    fig = _fig(fig, (5, 5))
    ax = fig.add_subplot(111)
    ax.plot(roc_res["fpr"], roc_res["tpr"], color=_c("line", 1), lw=1.5, label=f"AUC = {roc_res['auc']:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#999")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.legend(frameon=False)
    if title:
        ax.set_title(title)
    return fig


def calibration_plot(cal, conc, signal, fig=None, title="calibration"):
    fig = _fig(fig, (6, 4.5))
    ax = fig.add_subplot(111)
    conc, signal = np.asarray(conc, float), np.asarray(signal, float)
    ax.scatter(conc, signal, color=_pal()[0], zorder=3)
    xx = np.linspace(0, conc.max() * 1.05, 50)
    ax.plot(xx, cal.slope * xx + cal.intercept, color=_c("line", 1),
            label=f"y = {cal.slope:.4g}x + {cal.intercept:.3g}\nR² = {cal.r2:.4f}\nLOD = {cal.lod:.3g}  LOQ = {cal.loq:.3g}")
    ax.set_xlabel("concentration")
    ax.set_ylabel("signal")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(title)
    return fig


def trajectory(tc: pd.DataFrame, group_col: str, time_col: str, fig=None, title=None):
    fig = _fig(fig, (6, 4))
    ax = fig.add_subplot(111)
    cmap = _colors(tc[group_col])
    for g, sub in tc.groupby(group_col):
        sub = sub.sort_values(time_col)
        ax.errorbar(sub[time_col], sub["mean"], yerr=sub["std"].fillna(0), marker="o",
                    capsize=3, color=cmap[str(g)], label=str(g))
    ax.set_xlabel(time_col)
    ax.legend(fontsize=8, frameon=False)
    if title:
        ax.set_title(title)
    return fig


def dendrogram(Z, labels=None, fig=None, title="hierarchical clustering"):
    from scipy.cluster import hierarchy as h
    fig = _fig(fig, (8, 4))
    ax = fig.add_subplot(111)
    h.dendrogram(Z, labels=labels, ax=ax, leaf_rotation=90, leaf_font_size=7)
    ax.set_title(title)
    return fig


def correlation_heatmap(C: pd.DataFrame, fig=None, title="correlation"):
    fig = _fig(fig, (7, 6))
    ax = fig.add_subplot(111)
    im = ax.imshow(C.values, cmap=STYLE["cmap"], vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels(C.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(C)))
    ax.set_yticklabels(C.index, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(title)
    return fig


# ----------------------------------------------------------------- labelled spectrum
def _robust_top(ppm, y, ignore=((4.4, 5.2), (-0.3, 0.3))):
    m = np.ones(ppm.size, bool)
    for lo, hi in ignore:
        m &= ~((ppm >= lo) & (ppm <= hi))
    if m.sum() < 10:
        return float(np.max(y))
    return max(float(np.percentile(y[m], 99.95)), 0.2 * float(np.max(y[m])))


def label_positions(s, compounds, library, profile_result=None, mode="each"):
    """(ppm, height, label, compound index) for every labelled multiplet."""
    out = []
    y = np.real(s.data)
    for k, (_, row) in enumerate(compounds.iterrows()):
        try:
            comp = library[row["compound_id"]] if row.get("compound_id") else library.search(row["compound"])[0]
        except Exception:
            continue
        shifts = (profile_result.shifts.get(comp.id, {}) if profile_result is not None else {})
        pts = []
        for i, cl in enumerate(comp.visible_clusters()):
            c = cl.ppm + shifts.get(i, 0.0)
            w = max(cl.tol, 0.01) + max(abs(o) for o, _ in cl.lines) / s.sf
            m = s.region_mask(c - w, c + w)
            if not m.any():
                continue
            j = np.argmax(y[m])
            pts.append((float(s.ppm[m][j]), float(y[m][j]), cl.nH))
        if not pts:
            continue
        if mode == "once":
            pts = [max(pts, key=lambda t: t[1])]
        for x, h, _ in pts:
            out.append((x, h, row["compound"], k))
    return out


def _spread(xs, lo, hi, gap):
    """Move label x positions apart (keeping order) so neighbours are >= gap apart."""
    xs = list(xs)
    n = len(xs)
    if n == 0:
        return xs
    for _ in range(200):
        moved = False
        for i in range(1, n):  # xs sorted descending (ppm axis)
            if xs[i - 1] - xs[i] < gap:
                mid = (xs[i - 1] + xs[i]) / 2
                xs[i - 1], xs[i] = mid + gap / 2, mid - gap / 2
                moved = True
        if xs[0] > hi:
            shift = xs[0] - hi
            xs = [x - shift for x in xs]
        if xs[-1] < lo:
            shift = lo - xs[-1]
            xs = [x + shift for x in xs]
        if not moved:
            break
    return xs


def labelled_spectrum(s, compounds: pd.DataFrame, library, profile_result=None, region=(0.5, 9.5),
                      palette=None, show_fit=True, label_mode="each", title=None, split=True,
                      fig=None, fontsize=7, water=(4.45, 5.4)):
    """Spectrum with identified metabolites labelled on the peaks they were
    identified from (one colour per compound). Labels are spread along the top
    of each panel with leader lines to their peaks; names sharing a peak are
    merged. ``compounds``: consensus table (``compound``, ``compound_id``)."""
    if palette:
        set_palette(palette)
    pal = _pal()
    lo_r, hi_r = min(region), max(region)
    if split:
        panels = [(lo_r, min(hi_r, water[0])), (max(lo_r, water[1]), hi_r)]
    else:
        panels = [(lo_r, hi_r)]
    panels = [p for p in panels if p[1] - p[0] > 0.2]
    fig = _fig(fig, (13, 4.6 * len(panels) + (1.0 if label_mode == "numbers" else 0)))
    labs = label_positions(s, compounds, library, profile_result, "once" if label_mode == "once" else "each")
    y = np.real(s.data)
    for pi, (lo, hi) in enumerate(panels):
        ax = fig.add_subplot(len(panels), 1, pi + 1)
        m = s.region_mask(lo, hi)
        ax.plot(s.ppm[m], y[m], color="black", lw=0.6)
        top = _robust_top(s.ppm[m], y[m], ignore=(water, (-0.3, 0.3)))
        if show_fit and profile_result is not None:
            pm = (profile_result.ppm >= lo) & (profile_result.ppm <= hi)
            for k, (_, row) in enumerate(compounds.iterrows()):
                cur = profile_result.components.get(row.get("compound_id"))
                if cur is not None:
                    ax.fill_between(profile_result.ppm[pm], 0, cur[pm], color=pal[k % len(pal)], alpha=0.35, lw=0)
        # merge labels at (almost) the same peak
        pts = sorted([t for t in labs if lo <= t[0] <= hi], key=lambda t: -t[0])
        merged = []
        for x, h, name, k in pts:
            text = str(k + 1) if label_mode == "numbers" else name
            if merged and abs(merged[-1][0] - x) < 0.004:
                if text not in merged[-1][2]:
                    merged[-1][2].append(text)
                    merged[-1][3].append(k)
                merged[-1][1] = max(merged[-1][1], h)
            elif label_mode != "numbers" and any(text in mm[2] and abs(mm[0] - x) < 0.06 for mm in merged):
                continue  # same compound already labelled on this multiplet
            else:
                merged.append([x, h, [text], [k]])
        width = hi - lo
        char = width / 160.0
        gap = char * (1.6 if label_mode == "numbers" else 1.9)
        tx = _spread([mm[0] for mm in merged], lo + gap / 2, hi - gap / 2, gap)
        band = 1.12 * top
        for (x, h, texts, ks), xt in zip(merged, tx):
            col = pal[ks[0] % len(pal)] if len(ks) == 1 else "#333333"
            hy = min(h, top)
            ax.plot([x, x, xt], [hy + 0.02 * top, band - 0.10 * top, band - 0.02 * top], color=col, lw=0.5)
            ax.text(xt, band, " / ".join(texts), rotation=90, ha="center", va="bottom", fontsize=fontsize,
                    color=col, fontweight="bold" if label_mode == "numbers" else "normal")
        ax.set_xlim(hi, lo)
        ax.set_ylim(-0.03 * top, top * (2.3 if label_mode != "numbers" else 1.45))
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("chemical shift (ppm)")
    if label_mode == "numbers" and len(compounds):
        txt = "   ".join(f"{k + 1}: {n}" for k, n in enumerate(compounds["compound"]))
        fig.text(0.01, 0.005, txt, fontsize=fontsize, wrap=True, va="bottom")
    if title:
        fig.suptitle(title)
    return fig


def labelled_hsqc(s2d, matches: pd.DataFrame, library, offset=(0.0, 0.0), levels=None, region_f2=(0.5, 9.5),
                  region_f1=(5, 160), palette=None, fig=None, fontsize=7):
    """2D HSQC contour plot with the expected C-H peaks of matched compounds
    marked and labelled (offset = axis correction found by auto-referencing)."""
    if palette:
        set_palette(palette)
    fig = spectrum_2d(s2d, levels=levels, region_f2=region_f2, region_f1=region_f1, fig=fig)
    ax = fig.axes[0]
    pal = _pal()
    for k, (_, row) in enumerate(matches.iterrows()):
        try:
            comp = library[row["compound_id"]]
        except Exception:
            continue
        col = pal[k % len(pal)]
        for h, c, *_ in comp.hsqc_peaks():
            hh, cc = h - offset[0], c - offset[1]
            ax.plot(hh, cc, "o", mfc="none", mec=col, ms=9, mew=1.2)
            ax.annotate(comp.name, (hh, cc), xytext=(4, 4), textcoords="offset points", fontsize=fontsize,
                        color=col)
    return fig


# ----------------------------------------------------------------- GC-MS
def mirror_spectrum(q_mz, q_int, l_mz=None, l_int=None, title=None, query_label="measured",
                    library_label="library", fig=None, label_top=8):
    """Head-to-tail EI spectrum comparison (measured up, library down)."""
    fig = _fig(fig, (8, 4.5))
    ax = fig.add_subplot(111)
    q_mz, q_int = np.asarray(q_mz, float), np.asarray(q_int, float)
    qi = q_int / q_int.max() * 100 if q_int.size and q_int.max() > 0 else q_int
    ax.vlines(q_mz, 0, qi, color=_pal()[0], lw=1.4, label=query_label)
    for i in np.argsort(-qi)[:label_top]:
        ax.annotate(f"{q_mz[i]:.0f}", (q_mz[i], qi[i]), fontsize=7, ha="center", va="bottom")
    if l_mz is not None and len(l_mz):
        l_mz, l_int = np.asarray(l_mz, float), np.asarray(l_int, float)
        li = l_int / l_int.max() * 100
        ax.vlines(l_mz, 0, -li, color=_pal()[1 % len(_pal())], lw=1.4, label=library_label)
        for i in np.argsort(-li)[:label_top]:
            ax.annotate(f"{l_mz[i]:.0f}", (l_mz[i], -li[i]), fontsize=7, ha="center", va="top")
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_ylim(-115 if l_mz is not None else 0, 115)
    ax.set_xlabel("m/z")
    ax.set_ylabel("relative intensity (%)")
    ax.legend(fontsize=8, loc="upper right")
    if title:
        ax.set_title(title)
    return fig


def chromatogram(items, peaks=None, labels=None, fig=None, title="TIC", groups=None):
    """TIC traces (list of Chromatogram) with optional labelled peaks
    (``labels``: DataFrame with rt_min + name for the first chromatogram)."""
    fig = _fig(fig, (10, 4.5))
    ax = fig.add_subplot(111)
    ids = [c.sample_id for c in items]
    cmap = _colors(groups.reindex(ids).astype(str).values) if groups is not None else _colors(ids)
    for c in items:
        key = str(groups.get(c.sample_id)) if groups is not None else str(c.sample_id)
        ax.plot(c.rt_min, c.tic(), lw=0.8, color=cmap.get(key), label=c.sample_id)
    if labels is not None and len(items) and not labels.empty:
        tic = items[0].tic()
        for _, r in labels.iterrows():
            if str(r.get("name", "unknown")) == "unknown":
                continue
            k = int(np.argmin(np.abs(items[0].rt_min - r["rt_min"])))
            ax.annotate(str(r["name"])[:28], (r["rt_min"], tic[k]), xytext=(0, 8), textcoords="offset points",
                        rotation=90, fontsize=6.5, ha="center", va="bottom",
                        arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "#777777"})
        ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    ax.set_xlabel("retention time (min)")
    ax.set_ylabel("total ion current")
    if len(items) <= 12:
        ax.legend(fontsize=7)
    if title:
        ax.set_title(title)
    return fig


# ----------------------------------------------------------------- themed wrappers
def _themed(fn):
    import functools

    import matplotlib

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        with matplotlib.rc_context(_theme_rc()):
            return fn(*args, **kw)
    return wrapper


for _name in ("spectra", "profiling_fit", "compound_overlay", "spectrum_2d", "scores", "loadings_spectrum",
              "volcano", "bar_ranking", "heatmap", "boxplot", "group_bars", "splot", "permutation_plot",
              "roc_plot", "calibration_plot", "trajectory", "dendrogram", "correlation_heatmap",
              "labelled_spectrum", "labelled_hsqc", "mirror_spectrum", "chromatogram"):
    if _name in globals():
        globals()[_name] = _themed(globals()[_name])
del _name
