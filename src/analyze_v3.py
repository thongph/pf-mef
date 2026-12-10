"""Summary of PF-MEF v3 results (results_v3/) -> results_v3/SUMMARY_v3.md (+ CSV of every table).
    python analyze_v3.py
Pre-registered statistics (PREREG section 2-3): one-sided paired Wilcoxon (PF-MEF-S > competitor) over tasks,
Holm over the competitor family {SRLSP, NCMOD, LDSR, PF-MEF (frozen)}; mean +- std over tasks; 95 % bootstrap CI of
the mean paired difference (2000 resamples of tasks)."""
import os, glob, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.environ.get("PFMEF_RESULTS") or os.path.join(HERE, "..", "results_v3")  # PFMEF_RESULTS overrides the results folder
FAMILY = ["SRLSP", "NCMOD", "LDSR", "PF-MEF"]
SAMPLE_ORDER = ["PF-MEF-S", "PF-MEF", "SRLSP", "LDSR", "NCMOD", "RCPMOD Rw=0.7", "RCPMOD best-Rw (oracle)", "RCPMOD",
                "RCPMOD Rw=0.25", "RCPMOD Rw=0.5", "RCPMOD Rw=0.6", "HOAD", "SCoNE", "NC", "iForest", "kNN-d",
                "LOF-cat", "LOF-max", "ECOD-cat", "ECOD-max", "COPOD-cat", "COPOD-max"]
VIEW_ORDER = ["PF-MEF-V", "PF-MEF-V rho", "PF-MEF", "PF-MEF rho", "PF (1-mu)", "PF r", "SRLSP-view", "LDSR-view",
              "HOAD-view", "CrossPred", "NC-view", "kNN-d view", "iForest-view"]


def load(exp):
    fs = glob.glob(os.path.join(RES, exp, "*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def boot_ci(d, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return np.percentile(m, [2.5, 97.5])


def paired_table(P, a, others, family=FAMILY):
    rows = []
    for b in others:
        if b not in P or a not in P or a == b:
            continue
        q = P[[a, b]].dropna()
        if len(q) < 6:
            continue
        d = q[a] - q[b]
        p = wilcoxon(d, alternative="greater").pvalue if (d != 0).any() else 1.0
        lo, hi = boot_ci(d)
        rows.append(dict(vs=b, n=len(d), wins=int((d > 0).sum()), losses=int((d < 0).sum()), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p=p))
    t = pd.DataFrame(rows)
    if len(t):
        fam = t.vs.isin(family)
        t["p_holm"] = np.nan
        if fam.any():
            t.loc[fam, "p_holm"] = holm(t.loc[fam, "p"].values)
    return t


def fmt(t, nd=4):
    if not len(t):
        return "(no data)"
    t = t.copy()
    for c in ("p", "p_holm"):
        if c in t:
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1e}")
    return t.round(nd).to_markdown(index=False)


def sample_block(d, key, title, L, order=SAMPLE_ORDER, metric="AUC"):
    if not len(d):
        return
    meth = [m for m in order if m in d.method.unique()]
    L += [f"## {title}", ""]
    for met in [metric, "AP"]:
        mean = d.groupby(["dataset", "method"])[met].mean().unstack()[meth]
        sd = d.groupby(["dataset", "method"])[met].std().unstack()[meth]
        tab = mean.round(3).astype(str) + " ± " + sd.round(3).astype(str)
        tab.loc["MEAN"] = mean.mean().round(3).astype(str)
        L += [f"### {met} (mean ± sd over tasks)", "", tab.to_markdown(), ""]
    P = d.pivot_table(index=key, columns="method", values=metric)
    L += ["### Paired comparison of PF-MEF-S (one-sided Wilcoxon; Holm over SRLSP / NCMOD / LDSR / PF-MEF)", "",
          fmt(paired_table(P, "PF-MEF-S", meth)), ""]
    t = d[d.method.isin(meth)].groupby(["dataset", "setting", "method"])[metric].mean().unstack().dropna(axis=1)
    if t.shape[1] > 2:
        rk = t.rank(axis=1, ascending=False).mean().sort_values()
        L += ["Average rank (dataset x setting; methods with complete results): " + ", ".join(f"{k} {v:.2f}" for k, v in rk.items()), ""]


def _with_rcpmod(base_df, exps):
    """add NCMOD / RCPMOD rows from the deep runner; RCPMOD Rw variants (post-hoc ADDENDUM) + per-task oracle."""
    D = pd.concat([load(e) for e in exps], ignore_index=True)
    if not len(D):
        return base_df
    keep = D[D.method.isin(["NCMOD", "RCPMOD"]) | D.method.str.startswith("RCPMOD Rw=")].copy()
    rw = keep[keep.method.str.startswith("RCPMOD Rw=")]
    if len(rw):
        key = [c for c in ["dataset", "setting", "seed", "missing"] if c in rw and rw[c].notna().any()]
        idx = rw.groupby(key)["AUC"].idxmax()
        orc = rw.loc[idx].copy(); orc["method"] = "RCPMOD best-Rw (oracle)"
        keep = pd.concat([keep, orc], ignore_index=True)
    keep = keep[keep.method.isin(SAMPLE_ORDER)]
    exp = base_df.exp.iloc[0] if len(base_df) else None
    return pd.concat([base_df, keep.assign(exp=exp)], ignore_index=True)


def main():
    L = ["# PF-MEF v3 – summary", ""]
    key = ["dataset", "setting", "seed"]
    N1 = _with_rcpmod(load("N1"), ["DN", "DR", "DRF"])
    for g, nm in [("C", "N1 – group C"), ("AB", "N1 – groups A+B")]:
        sample_block(N1[N1.group == g] if len(N1) else N1, key, nm, L)
    NE = load("NE")
    for g in ["E-real", "E-split"]:
        sample_block(NE[NE.group == g] if len(NE) else NE, key, f"NE – group {g} (PRIMARY confirmation, H1)", L)
    if len(NE):
        sample_block(NE, key, "NE – group E-all (H1)", L)
    N3 = _with_rcpmod(load("N3"), ["DN3", "DR3", "DRF3"])
    sample_block(N3, ["dataset", "missing", "setting", "seed"], "N3 – missing views, group C", L)
    N3E = load("N3E")
    sample_block(N3E, ["dataset", "missing", "setting", "seed"], "N3E – missing views, group E (H2)", L)
    for e, nm in [("NL", "NL – contamination 5 %"), ("NH", "NH – contamination 30 %")]:
        x = load(e)
        for g in ["C", "AB"]:
            sample_block(x[x.group == g] if len(x) else x, key, f"{nm}, group {g}", L)
    DL = load("DL")
    sample_block(DL, ["dataset", "setting", "seed"], "DL – LDSR on group C (stratified sub-samples n = 1500)", L,
                 order=["PF-MEF-S", "PF-MEF", "SRLSP", "LDSR"])
    # outlier types and ablation of PF-MEF-S
    for g in ["C", "AB"]:
        x = N1[N1.group == g] if len(N1) else N1
        if len(x):
            meth = [m for m in SAMPLE_ORDER if m in x.method.unique()]
            L += [f"## AUC by outlier type, group {g}", "", x[x.method.isin(meth)].groupby("method")[["AUC_attr", "AUC_class", "AUC_clattr"]].mean().loc[meth].round(3).to_markdown(), ""]
            ab = [m for m in ["PF-MEF-S", "S -typicality", "S mean-agg", "S -spectral", "S -selfrep", "PF-MEF",
                              "2S max", "2S mean", "2S ranksum", "2S 1-t only", "2S rho only"] if m in x.method.unique()]
            L += [f"## Ablation of PF-MEF-S and no-PFS two-score baselines, group {g}", "",
                  x[x.method.isin(ab)].groupby("method")[["AUC", "AP"]].mean().loc[ab].round(4).to_markdown(), "",
                  fmt(paired_table(x.pivot_table(index=key, columns="method", values="AUC"), "PF-MEF-S", ab[1:], family=[])), ""]
    # localisation
    for e, k2 in [("L1", ["dataset", "setting", "seed"]), ("L2", ["dataset", "rate", "seed"]), ("L3", ["dataset", "missing", "setting", "seed"]),
                  ("L2E", ["dataset", "rate", "seed"])]:
        x = load(e)
        if not len(x):
            continue
        for g in sorted(x.group.unique()):
            y = x[x.group == g]; meth = [m for m in VIEW_ORDER + ["2S max", "2S mean", "2S ranksum", "2S 1-t only"] if m in y.method.unique()]
            cols = ["AUROC", "AP"] + (["AUROC_in_outliers"] if "AUROC_in_outliers" in y and y.AUROC_in_outliers.notna().any() else [])
            if e.startswith("L2"):
                L += [f"## {e} – group {g}, by mismatch rate (AUROC)", "", y.groupby(["rate", "method"]).AUROC.mean().unstack()[meth].round(3).to_markdown(), ""]
            L += [f"## {e} – group {g}", "", y.groupby("method")[cols].mean().loc[meth].round(4).to_markdown(), ""]
            P = y.pivot_table(index=k2, columns="method", values="AUROC")
            for a in ["PF-MEF-V", "PF-MEF-V rho"]:
                L += [f"Paired: {a}", "", fmt(paired_table(P, a, meth, family=["SRLSP-view"])), ""]
    # hesitation (selective localisation) and explanation accuracy, from the NPZ files
    for e in ["L1", "L3"]:
        fs = sorted(glob.glob(os.path.join(RES, e, "*.npz")))
        if not fs:
            continue
        rows = []
        from sklearn.metrics import roc_auc_score
        for f in fs:
            z = np.load(f); ok = z["obs"] & ~np.isnan(z["PF-MEF-V"]); y = z["vmask"][ok]; s = z["PF-MEF-V"][ok]; pi = z["pi"][ok]
            ds = os.path.basename(f).split("_")[1]
            for q in [0.5, 0.7, 0.9, 1.0]:
                sel = pi <= np.quantile(pi, q)
                if 0 < y[sel].sum() < sel.sum():
                    rows.append(dict(dataset=ds, q=q, AUROC=roc_auc_score(y[sel], s[sel])))
            if e == "L1":
                pt = z["ptype"][ok]; c = pt > 0
                if c.sum():
                    pred = np.where(z["eta"][ok][c] > z["xi"][ok][c], 1, 2); true = pt[c]
                    t1, rho = 1 - z["PF-MEF-V"][ok], None
                    acc = (pred == true).mean(); bacc = np.mean([(pred[true == k] == k).mean() for k in (1, 2) if (true == k).any()])
                    rows.append(dict(dataset=ds, q=-1, acc=acc, bacc=bacc))
        r = pd.DataFrame(rows)
        s = r[r.q > 0].groupby(["dataset", "q"]).AUROC.mean().unstack()
        mono = (s.diff(axis=1).iloc[:, 1:] <= 1e-12).all(axis=1)
        L += [f"## Hesitation pi – selective localisation ({e}; AUROC on the q fraction of pairs with lowest pi)", "",
              s.round(4).to_markdown(), "", f"Monotone (non-increasing in q) on {int(mono.sum())}/{len(mono)} data sets "
              f"(pre-registered criterion: >= 2/3 in both L1 and L3).", ""]
        if e == "L1" and "acc" in r:
            L += ["## Explanation accuracy (L1, corrupted pairs: eta > xi -> uninformative, else contradicted)", "",
                  r[r.q == -1].groupby("dataset")[["acc", "bacc"]].mean().round(3).to_markdown(), "",
                  f"Mean: acc {r[r.q == -1].acc.mean():.3f}, balanced acc {r[r.q == -1].bacc.mean():.3f}", ""]
    SE = load("SE")
    if len(SE):
        L += ["## Sensitivity (C + B, s1/s4, seeds 0-4): mean over tasks", "",
              SE.groupby("var")[["AUC_S", "AP_S", "AUROC_V", "AP_V"]].mean().round(4).to_markdown(), "",
              "Estimated K' (eigengap) vs K: " + SE[SE["var"] == "Kp=eig"].groupby("dataset")[["K", "Kp"]].first().to_string().replace("\n", "; "), ""]
    out = os.path.join(RES, "SUMMARY_v3.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
