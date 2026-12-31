"""Univariate statistics on a samples x features table."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TESTS = ("welch", "student", "mannwhitney", "paired", "wilcoxon", "anova", "kruskal")
CORRECTIONS = ("fdr_bh", "fdr_by", "bonferroni", "holm", "none")


def p_adjust(p, method: str = "fdr_bh") -> np.ndarray:
    p = np.asarray(p, float)
    if method == "none":
        return p
    from statsmodels.stats.multitest import multipletests
    ok = np.isfinite(p)
    out = np.full_like(p, np.nan)
    if ok.any():
        out[ok] = multipletests(p[ok], method=method)[1]
    return out


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def two_group(table: pd.DataFrame, groups: pd.Series, group_a: str, group_b: str,
              test: str = "welch", correction: str = "fdr_bh", log2_fc: bool = True,
              pseudocount: float | None = None) -> pd.DataFrame:
    """Fold change (b vs a), p values, adjusted p, effect size per feature."""
    g = groups.reindex(table.index).astype(str)
    A = table[g == group_a]
    B = table[g == group_b]
    if len(A) < 1 or len(B) < 1:
        raise ValueError(f"need samples in both groups ({group_a}: {len(A)}, {group_b}: {len(B)})")
    pc = pseudocount if pseudocount is not None else max(float(np.nanmin(table.values[table.values > 0])) / 2
                                                         if (table.values > 0).any() else 1e-9, 1e-12)
    rows = []
    for col in table.columns:
        a, b = A[col].to_numpy(float), B[col].to_numpy(float)
        p = np.nan
        try:
            if test == "welch" and len(a) > 1 and len(b) > 1:
                p = stats.ttest_ind(b, a, equal_var=False).pvalue
            elif test == "student" and len(a) > 1 and len(b) > 1:
                p = stats.ttest_ind(b, a, equal_var=True).pvalue
            elif test == "mannwhitney":
                p = stats.mannwhitneyu(b, a, alternative="two-sided").pvalue
            elif test == "paired":
                p = stats.ttest_rel(b, a).pvalue
            elif test == "wilcoxon":
                p = stats.wilcoxon(b, a).pvalue
        except ValueError:
            p = np.nan
        ma, mb = np.mean(a), np.mean(b)
        fc = (mb + pc) / (ma + pc) if (ma + pc) > 0 and (mb + pc) > 0 else np.nan
        rows.append({"feature": col, f"mean_{group_a}": ma, f"mean_{group_b}": mb,
                     "fold_change": fc, "log2_fc": np.log2(fc) if fc and fc > 0 else np.nan,
                     "p_value": p, "cohens_d": cohens_d(b, a) if len(a) > 1 and len(b) > 1 else np.nan})
    df = pd.DataFrame(rows).set_index("feature")
    df["p_adj"] = p_adjust(df["p_value"].to_numpy(), correction)
    df["neg_log10_p"] = -np.log10(df["p_value"].clip(lower=1e-300))
    return df.sort_values("p_value")


def multi_group(table: pd.DataFrame, groups: pd.Series, test: str = "anova",
                correction: str = "fdr_bh", posthoc: bool = True) -> pd.DataFrame:
    g = groups.reindex(table.index).astype(str)
    levels = sorted(g.unique())
    rows = []
    for col in table.columns:
        samples = [table.loc[g == lv, col].to_numpy(float) for lv in levels]
        samples = [s for s in samples if len(s) > 0]
        try:
            if test == "kruskal":
                stat, p = stats.kruskal(*samples)
            else:
                stat, p = stats.f_oneway(*samples)
        except ValueError:
            stat, p = np.nan, np.nan
        row = {"feature": col, "statistic": stat, "p_value": p}
        for lv, s in zip(levels, samples):
            row[f"mean_{lv}"] = float(np.mean(s))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("feature")
    df["p_adj"] = p_adjust(df["p_value"].to_numpy(), correction)
    return df.sort_values("p_value")


def tukey_hsd(table: pd.DataFrame, groups: pd.Series, feature: str) -> pd.DataFrame:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    g = groups.reindex(table.index).astype(str)
    res = pairwise_tukeyhsd(table[feature].to_numpy(float), g.to_numpy())
    return pd.DataFrame(res.summary().data[1:], columns=res.summary().data[0])


def normality(table: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    g = groups.reindex(table.index).astype(str)
    rows = []
    for col in table.columns:
        row = {"feature": col}
        for lv in sorted(g.unique()):
            x = table.loc[g == lv, col].to_numpy(float)
            row[f"shapiro_p_{lv}"] = stats.shapiro(x).pvalue if len(x) >= 3 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")


def correlation_matrix(table: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    return table.corr(method=method)


def time_course(table: pd.DataFrame, meta: pd.DataFrame, time_col: str, group_col: str,
                feature: str) -> pd.DataFrame:
    """Mean +/- SD of a feature per group and time point (for trajectory plots)."""
    df = meta[[time_col, group_col]].copy()
    df["value"] = table[feature].reindex(meta.index)
    return df.groupby([group_col, time_col])["value"].agg(["mean", "std", "count"]).reset_index()


def power_analysis(table: pd.DataFrame, groups: pd.Series, group_a: str, group_b: str,
                   alpha: float = 0.05, fdr: bool = True, sizes=(3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50),
                   changed_only: bool = True) -> pd.DataFrame:
    """Predicted average power vs. number of samples per group, from the effect
    sizes (Cohen's d) seen in a pilot study (as MetaboAnalyst's power analysis).

    ``changed_only``: average over the features that look changed in the pilot
    (p < 0.05; all features if none) - the power to detect real changes, not
    diluted by unchanged metabolites. With ``fdr`` the per-test alpha is shrunk
    to alpha x the fraction of changed features (an FDR-like correction)."""
    from scipy.stats import nct, norm, t as tdist
    a = table[groups == group_a]
    b = table[groups == group_b]
    d = pd.Series([cohens_d(a[c].dropna(), b[c].dropna()) for c in table.columns], index=table.columns).abs()
    pil = two_group(table, groups, group_a, group_b, "welch", "none")["p_value"].reindex(table.columns)
    changed = pil < 0.05
    if changed_only and changed.any():
        d = d[changed]
    d = d[np.isfinite(d)].to_numpy()
    if d.size == 0:
        raise ValueError("no feature has a finite effect size")
    frac = float(changed.mean())
    a_eff = alpha * max(frac, 1.0 / max(len(pil), 1)) if fdr else alpha
    rows = []
    for n in sizes:
        df = 2 * n - 2
        crit = tdist.ppf(1 - a_eff / 2, df)
        ncp = d * np.sqrt(n / 2)
        with np.errstate(all="ignore"):
            pw = 1 - nct.cdf(crit, df, ncp) + nct.cdf(-crit, df, ncp)
        approx = norm.cdf(ncp - crit) + norm.cdf(-ncp - crit)   # large n: normal approximation
        pw = np.clip(np.where(np.isfinite(pw), pw, approx), 0, 1)
        rows.append({"n_per_group": n, "mean_power": float(np.mean(pw)), "median_power": float(np.median(pw)),
                     "alpha_per_test": a_eff, "n_features_used": int(d.size), "median_abs_d": float(np.median(d))})
    return pd.DataFrame(rows)


def correlation_network(table: pd.DataFrame, method: str = "spearman", threshold: float = 0.7,
                        alpha: float = 0.05, max_features: int = 60) -> pd.DataFrame:
    """Edges of a metabolite correlation network: feature pairs with
    |r| >= ``threshold`` and FDR-adjusted p <= ``alpha`` (computed on the
    ``max_features`` most variable features)."""
    from scipy import stats as sst
    cols = list(table.var().sort_values(ascending=False).index[:max_features])
    T = table[cols]
    n = T.shape[0]
    r = T.corr(method=method).to_numpy()
    iu = np.triu_indices(len(cols), 1)
    rv = np.clip(r[iu], -0.999999, 0.999999)
    tval = rv * np.sqrt(max(n - 2, 1) / (1 - rv ** 2))
    p = 2 * sst.t.sf(np.abs(tval), max(n - 2, 1))
    padj = p_adjust(p, "fdr_bh")
    keep = (np.abs(rv) >= threshold) & (padj <= alpha)
    return pd.DataFrame({"source": [cols[i] for i in iu[0][keep]], "target": [cols[j] for j in iu[1][keep]],
                         "r": rv[keep], "p_adj": padj[keep]}).sort_values("r", key=np.abs, ascending=False,
                                                                          ignore_index=True)
