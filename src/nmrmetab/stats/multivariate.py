"""Multivariate statistics: PCA, PLS-DA, OPLS-DA (with VIP, cross-validated
Q2, permutation tests), hierarchical clustering, ROC, random forest."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, KFold


# --------------------------------------------------------------------------- PCA
@dataclass
class PCAResult:
    scores: pd.DataFrame
    loadings: pd.DataFrame
    explained: np.ndarray
    t2_limit: float
    hotelling_t2: pd.Series
    q_residuals: pd.Series


def pca(X: pd.DataFrame, n_components: int = 5, alpha: float = 0.95) -> PCAResult:
    n_components = int(min(n_components, X.shape[0] - 1 if X.shape[0] > 1 else 1, X.shape[1]))
    n_components = max(n_components, 1)
    m = PCA(n_components=n_components)
    T = m.fit_transform(X.values)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    scores = pd.DataFrame(T, index=X.index, columns=cols)
    load = pd.DataFrame(m.components_.T, index=X.columns, columns=cols)
    n, a = X.shape[0], min(2, n_components)
    if n > a + 1:
        t2_lim = a * (n - 1) * (n + 1) / (n * (n - a)) * stats.f.ppf(alpha, a, n - a)
    else:
        t2_lim = np.nan
    lam = T.var(axis=0, ddof=1)
    t2 = pd.Series(np.sum(T[:, :a] ** 2 / np.where(lam[:a] == 0, 1, lam[:a]), axis=1), index=X.index)
    recon = T @ m.components_ + m.mean_
    q = pd.Series(np.sum((X.values - recon) ** 2, axis=1), index=X.index)
    return PCAResult(scores, load, m.explained_variance_ratio_, float(t2_lim), t2, q)


def confidence_ellipse(x, y, alpha: float = 0.95, n: int = 100) -> np.ndarray:
    """Points of a Hotelling-type confidence ellipse for 2D scores."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.empty((0, 2))
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    # 95 % data ellipse (chi-square, 2 dof) - stable for small groups, unlike the
    # Hotelling prediction region which explodes for n = 3-4
    scale = np.sqrt(stats.chi2.ppf(alpha, 2))
    t = np.linspace(0, 2 * np.pi, n)
    circ = np.stack([np.cos(t), np.sin(t)])
    ell = vecs @ (np.sqrt(np.clip(vals, 0, None))[:, None] * circ) * scale
    return (ell + np.array([[x.mean()], [y.mean()]])).T


# ------------------------------------------------------------------------ helpers
def _encode(y) -> tuple[np.ndarray, list]:
    y = pd.Series(y).astype(str).to_numpy()
    classes = sorted(np.unique(y))
    if len(classes) == 2:
        return (y == classes[1]).astype(float)[:, None], classes
    Y = np.column_stack([(y == c).astype(float) for c in classes])
    return Y, classes


def vip_scores(pls: PLSRegression) -> np.ndarray:
    t = pls.x_scores_
    w = pls.x_weights_
    q = pls.y_loadings_
    p, h = w.shape
    s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
    total = np.sum(s)
    wn = (w / np.linalg.norm(w, axis=0)) ** 2
    return np.sqrt(p * (wn @ s).ravel() / total)


# ----------------------------------------------------------------------- PLS-DA
@dataclass
class PLSDAResult:
    scores: pd.DataFrame
    loadings: pd.DataFrame
    vip: pd.Series
    coefficients: pd.Series
    r2x: float
    r2y: float
    q2: float
    accuracy_cv: float
    classes: list
    n_components: int
    permutation: dict = field(default_factory=dict)
    predictions_cv: np.ndarray | None = None


def _cv_splitter(y, folds):
    y = pd.Series(y).astype(str).to_numpy()
    counts = pd.Series(y).value_counts()
    folds = int(max(2, min(folds, counts.min() if counts.min() >= 2 else len(y))))
    if counts.min() >= folds:
        return StratifiedKFold(folds, shuffle=True, random_state=0), folds
    return KFold(min(folds, len(y)), shuffle=True, random_state=0), folds


def _q2_and_acc(X, Y, y_lab, n_comp, folds, classes):
    split, _ = _cv_splitter(y_lab, folds)
    press, tss = 0.0, np.sum((Y - Y.mean(axis=0)) ** 2)
    pred = np.zeros_like(Y)
    for tr, te in split.split(X, y_lab):
        if len(np.unique(np.asarray(y_lab)[tr])) < 2:
            continue
        m = PLSRegression(n_components=min(n_comp, len(tr) - 1, X.shape[1]), scale=False)
        m.fit(X[tr], Y[tr])
        pred[te] = m.predict(X[te]).reshape(len(te), -1)
    press = np.sum((Y - pred) ** 2)
    q2 = 1 - press / tss if tss > 0 else np.nan
    if Y.shape[1] == 1:
        lab = np.where(pred[:, 0] > 0.5, classes[1], classes[0])
    else:
        lab = np.array(classes)[np.argmax(pred, axis=1)]
    acc = float(np.mean(lab == np.asarray(y_lab).astype(str)))
    return float(q2), acc, pred


def plsda(X: pd.DataFrame, y, n_components: int = 2, cv_folds: int = 7,
          n_permutations: int = 0, random_state: int = 0) -> PLSDAResult:
    y = pd.Series(y, index=X.index).astype(str)
    Y, classes = _encode(y)
    n_components = int(max(1, min(n_components, X.shape[0] - 1, X.shape[1])))
    A = X.values
    m = PLSRegression(n_components=n_components, scale=False).fit(A, Y)
    T = m.x_scores_
    cols = [f"t{i + 1}" for i in range(n_components)]
    r2x = float(np.sum(T @ m.x_loadings_.T * (A - A.mean(0))) / np.sum((A - A.mean(0)) ** 2))
    Yhat = m.predict(A).reshape(Y.shape)
    r2y = float(1 - np.sum((Y - Yhat) ** 2) / np.sum((Y - Y.mean(0)) ** 2))
    q2, acc, pred = _q2_and_acc(A, Y, y.to_numpy(), n_components, cv_folds, classes)
    perm = {}
    if n_permutations:
        rng = np.random.default_rng(random_state)
        q2s, r2s = [], []
        for _ in range(n_permutations):
            yp = rng.permutation(y.to_numpy())
            Yp, _ = _encode(yp)
            mp = PLSRegression(n_components=n_components, scale=False).fit(A, Yp)
            r2s.append(1 - np.sum((Yp - mp.predict(A).reshape(Yp.shape)) ** 2) / np.sum((Yp - Yp.mean(0)) ** 2))
            q2s.append(_q2_and_acc(A, Yp, yp, n_components, cv_folds, classes)[0])
        q2s, r2s = np.array(q2s), np.array(r2s)
        perm = {"q2_perm": q2s, "r2y_perm": r2s,
                "p_q2": float((np.sum(q2s >= q2) + 1) / (n_permutations + 1)),
                "p_r2y": float((np.sum(r2s >= r2y) + 1) / (n_permutations + 1))}
    coef = np.asarray(m.coef_)
    coef = coef.reshape(-1) if coef.size == X.shape[1] else coef[0].reshape(-1)
    return PLSDAResult(
        scores=pd.DataFrame(T, index=X.index, columns=cols),
        loadings=pd.DataFrame(m.x_loadings_, index=X.columns, columns=cols),
        vip=pd.Series(vip_scores(m), index=X.columns, name="VIP").sort_values(ascending=False),
        coefficients=pd.Series(coef[: X.shape[1]], index=X.columns),
        r2x=r2x, r2y=r2y, q2=q2, accuracy_cv=acc, classes=classes, n_components=n_components,
        permutation=perm, predictions_cv=pred)


# ----------------------------------------------------------------------- OPLS-DA
@dataclass
class OPLSResult:
    t_pred: pd.Series
    t_orth: pd.DataFrame
    p_pred: pd.Series
    p_corr: pd.Series        # correlation loading (S-plot y-axis)
    vip: pd.Series
    r2x_pred: float
    r2x_orth: float
    r2y: float
    q2: float
    classes: list


def _opls_fit(X, y, n_orth):
    """Trygg & Wold (2002) single-y OPLS. X, y centred."""
    Xr = X.copy()
    w = X.T @ y / (y @ y)
    w /= np.linalg.norm(w)
    T_o, P_o, W_o = [], [], []
    for _ in range(n_orth):
        t = Xr @ w
        p = Xr.T @ t / (t @ t)
        wo = p - (w @ p) * w
        wo /= np.linalg.norm(wo) + 1e-30
        to = Xr @ wo
        po = Xr.T @ to / (to @ to)
        Xr = Xr - np.outer(to, po)
        T_o.append(to); P_o.append(po); W_o.append(wo)
    t = Xr @ w
    p = Xr.T @ t / (t @ t)
    c = y @ t / (t @ t)
    return dict(w=w, t=t, p=p, c=c, T_o=np.array(T_o).T if T_o else np.zeros((len(y), 0)),
                P_o=np.array(P_o).T if P_o else np.zeros((X.shape[1], 0)),
                W_o=np.array(W_o).T if W_o else np.zeros((X.shape[1], 0)))


def _opls_predict(model, X):
    Xr = X.copy()
    for k in range(model["W_o"].shape[1]):
        to = Xr @ model["W_o"][:, k]
        Xr = Xr - np.outer(to, model["P_o"][:, k])
    return (Xr @ model["w"]) * model["c"]


def oplsda(X: pd.DataFrame, y, n_orth: int = 1, cv_folds: int = 7) -> OPLSResult:
    y = pd.Series(y, index=X.index).astype(str)
    classes = sorted(y.unique())
    if len(classes) != 2:
        raise ValueError("OPLS-DA needs exactly two groups")
    yv = (y.to_numpy() == classes[1]).astype(float)
    A = X.values.astype(float)
    mu = A.mean(axis=0)
    Ac = A - mu
    yc = yv - yv.mean()
    mdl = _opls_fit(Ac, yc, n_orth)
    ss = np.sum(Ac ** 2)
    r2x_pred = float(np.sum(np.outer(mdl["t"], mdl["p"]) ** 2) / ss)
    r2x_orth = float(sum(np.sum(np.outer(mdl["T_o"][:, k], mdl["P_o"][:, k]) ** 2)
                         for k in range(mdl["T_o"].shape[1])) / ss)
    yhat = mdl["t"] * mdl["c"]
    r2y = float(1 - np.sum((yc - yhat) ** 2) / np.sum(yc ** 2))
    split, _ = _cv_splitter(y.to_numpy(), cv_folds)
    pred = np.zeros_like(yc)
    for tr, te in split.split(A, y.to_numpy()):
        m_tr = A[tr].mean(axis=0)
        y_tr = yv[tr] - yv[tr].mean()
        mm = _opls_fit(A[tr] - m_tr, y_tr, n_orth)
        pred[te] = _opls_predict(mm, A[te] - m_tr) + yv[tr].mean() - yv.mean()
    q2 = float(1 - np.sum((yc - pred) ** 2) / np.sum(yc ** 2))
    t = mdl["t"]
    p_corr = np.array([np.corrcoef(t, Ac[:, j])[0, 1] if np.std(Ac[:, j]) > 0 else 0.0
                       for j in range(Ac.shape[1])])
    # VIP of the predictive component
    w = mdl["w"]
    vip = np.sqrt(len(w) * w ** 2)
    return OPLSResult(
        t_pred=pd.Series(t, index=X.index, name="t_pred"),
        t_orth=pd.DataFrame(mdl["T_o"], index=X.index,
                            columns=[f"t_orth{k + 1}" for k in range(mdl["T_o"].shape[1])]),
        p_pred=pd.Series(mdl["p"], index=X.columns, name="p_pred"),
        p_corr=pd.Series(p_corr, index=X.columns, name="p_corr"),
        vip=pd.Series(vip, index=X.columns, name="VIP").sort_values(ascending=False),
        r2x_pred=r2x_pred, r2x_orth=r2x_orth, r2y=r2y, q2=q2, classes=classes)


# ------------------------------------------------------------------- clustering
def hierarchical(X: pd.DataFrame, method: str = "ward", metric: str = "euclidean",
                 axis: int = 0):
    data = X.values if axis == 0 else X.values.T
    if method == "ward":
        metric = "euclidean"
    return hierarchy.linkage(data, method=method, metric=metric)


def kmeans(X: pd.DataFrame, k: int = 2, random_state: int = 0) -> pd.Series:
    from sklearn.cluster import KMeans
    lab = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X.values)
    return pd.Series(lab, index=X.index, name="cluster")


# ------------------------------------------------------------------- ROC / RF
def roc(values, y, positive: str | None = None) -> dict:
    from sklearn.metrics import roc_auc_score, roc_curve
    y = pd.Series(y).astype(str).to_numpy()
    classes = sorted(np.unique(y))
    pos = positive or classes[-1]
    yt = (y == pos).astype(int)
    v = np.asarray(values, float)
    auc = roc_auc_score(yt, v)
    if auc < 0.5:
        v, auc = -v, 1 - auc
    fpr, tpr, thr = roc_curve(yt, v)
    return {"auc": float(auc), "fpr": fpr, "tpr": tpr, "thresholds": thr, "positive": pos}


def roc_table(table: pd.DataFrame, y) -> pd.DataFrame:
    rows = [{"feature": c, "auc": roc(table[c], y)["auc"]} for c in table.columns]
    return pd.DataFrame(rows).set_index("feature").sort_values("auc", ascending=False)


def random_forest(X: pd.DataFrame, y, n_estimators: int = 500, random_state: int = 0) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    y = pd.Series(y, index=X.index).astype(str)
    rf = RandomForestClassifier(n_estimators=n_estimators, oob_score=len(X) > 4,
                                random_state=random_state).fit(X.values, y.values)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return {"importance": imp, "oob_accuracy": getattr(rf, "oob_score_", np.nan), "model": rf}


# ------------------------------------------------------------ PCA diagnostics
def pca_diagnostics(X: pd.DataFrame, n_components: int = 2, alpha: float = 0.95) -> pd.DataFrame:
    """SIMCA-style outlier table: Hotelling T² (strong outliers - far from the
    centre inside the model) and Q residuals / DModX (moderate outliers - badly
    described by the model), each with its ``alpha`` limit. Q limit:
    Jackson & Mudholkar (1979)."""
    r = pca(X, n_components, alpha)
    a = r.scores.shape[1]
    Xc = X.values - X.values.mean(axis=0)
    ev = np.linalg.svd(Xc, compute_uv=False) ** 2 / max(X.shape[0] - 1, 1)
    rest = ev[a:]
    q_lim = np.nan
    if rest.size and rest.sum() > 0:
        t1, t2, t3 = rest.sum(), (rest ** 2).sum(), (rest ** 3).sum()
        h0 = 1 - 2 * t1 * t3 / (3 * t2 ** 2)
        if h0 > 0:
            c = stats.norm.ppf(alpha)
            q_lim = t1 * (c * np.sqrt(2 * t2 * h0 ** 2) / t1 + 1 + t2 * h0 * (h0 - 1) / t1 ** 2) ** (1 / h0)
    k = X.shape[1]
    dmodx = np.sqrt(r.q_residuals / max(k - a, 1))
    out = pd.DataFrame({"hotelling_T2": r.hotelling_t2, "T2_limit": r.t2_limit, "Q_residual": r.q_residuals,
                        "Q_limit": q_lim, "DModX": dmodx})
    out["T2_outlier"] = out["hotelling_T2"] > out["T2_limit"]
    out["Q_outlier"] = out["Q_residual"] > out["Q_limit"]
    return out


# --------------------------------------------------------------------- ASCA
@dataclass
class ASCAResult:
    effects: pd.DataFrame                       # effect, SSQ %, p (permutation)
    scores: dict = field(default_factory=dict)  # effect -> DataFrame (sample scores of effect + residuals)
    loadings: dict = field(default_factory=dict)
    explained: dict = field(default_factory=dict)


def asca(X: pd.DataFrame, design: pd.DataFrame, interaction: bool = True, n_permutations: int = 200,
         n_components: int = 2, seed: int = 0) -> ASCAResult:
    """ANOVA-simultaneous component analysis (Smilde et al. 2005) for designs
    with one or two factors (e.g. treatment x time): the centred data are split
    into effect matrices (factor level means, interaction) plus residuals; each
    effect is tested by permuting its labels and summarised by a PCA of the
    effect matrix (scores shown with residuals added back)."""
    Xv = X.values - X.values.mean(axis=0)
    facs = [c for c in design.columns][:2]
    D = design.loc[X.index, facs].astype(str)
    ss_tot = float((Xv ** 2).sum())

    def effect_matrix(labels, R):
        E = np.zeros_like(R)
        for lv in np.unique(labels):
            m = labels == lv
            E[m] = R[m].mean(axis=0)
        return E

    def decompose(Dv):
        eff = {}
        R = Xv.copy()
        for f in facs:
            eff[f] = effect_matrix(Dv[f], Xv)
        if interaction and len(facs) == 2:
            cell = np.array([f"{a}|{b}" for a, b in zip(Dv[facs[0]], Dv[facs[1]])])
            eff[f"{facs[0]} x {facs[1]}"] = effect_matrix(cell, Xv) - eff[facs[0]] - eff[facs[1]]
        R = Xv - sum(eff.values())
        return eff, R

    labels = {f: D[f].to_numpy() for f in facs}
    eff, R = decompose(labels)
    ssq = {k: float((v ** 2).sum()) for k, v in eff.items()}
    rng = np.random.default_rng(seed)
    pvals = {}
    for k in eff:
        if n_permutations <= 0:
            pvals[k] = np.nan
            continue
        cnt = 0
        for _ in range(n_permutations):
            perm = {f: rng.permutation(labels[f]) for f in facs} if " x " in k else \
                   {f: (rng.permutation(labels[f]) if f == k else labels[f]) for f in facs}
            e2, _ = decompose(perm)
            if float((e2[k] ** 2).sum()) >= ssq[k]:
                cnt += 1
        pvals[k] = (cnt + 1) / (n_permutations + 1)
    rows = [{"effect": k, "SSQ_percent": round(100 * ssq[k] / ss_tot, 2), "p_value": pvals[k]} for k in eff]
    rows.append({"effect": "residuals", "SSQ_percent": round(100 * float((R ** 2).sum()) / ss_tot, 2),
                 "p_value": np.nan})
    res = ASCAResult(pd.DataFrame(rows))
    for k, E in eff.items():
        nc = int(min(n_components, np.linalg.matrix_rank(E) or 1, E.shape[1]))
        m = PCA(n_components=max(nc, 1)).fit(E)
        cols = [f"PC{i + 1}" for i in range(m.n_components_)]
        res.scores[k] = pd.DataFrame((E + R) @ m.components_.T, index=X.index, columns=cols)
        res.loadings[k] = pd.DataFrame(m.components_.T, index=X.columns, columns=cols)
        res.explained[k] = m.explained_variance_ratio_
    return res
