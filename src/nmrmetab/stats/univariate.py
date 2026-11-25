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
