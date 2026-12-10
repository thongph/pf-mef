"""Rebuild the numbers of the paper's result tables (Tables 2 and 4-10) and the within-sample analysis of
Section 7.4 from the per-run CSV files in ../results_v3.

    python paper_tables.py            # writes ../results_v3/PAPER_TABLES.md

Every cell is "mean ± sd over runs" (settings x seeds). Group rows ("Mean C", "Mean E-all", ...) pool all runs of
the group, so their sd also contains the differences between data sets. The pre-registered tests (Table 3) are
written by analyze_v3.py into ../results_v3/SUMMARY_v3.md.
"""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("PFMEF_RESULTS") or os.path.join(HERE, "..", "results_v3")  # PFMEF_RESULTS overrides the results folder

C = ["BDGP", "CiteSeer", "Cora", "ACM"]
A = ["Reuters-1500", "NUS-WIDE", "OutdoorScene", "100Leaves", "ALOI", "MNIST-10k"]
B = ["Scene-15", "LandUse-21", "ORL", "BUAA-VisNir", "ProteinFold", "Wikipedia"]
REAL = ["COIL20-MV", "Fashion-MV", "KMNIST-MV", "USPS-MV", "NG5-MV"]
SPLIT = ["Yeast", "Ecoli", "PenDigits", "Waveform"]
TWO_VIEW = {"BUAA-VisNir", "Wikipedia", "BDGP", "CiteSeer", "Yeast", "Ecoli"}


def load(*exps):
    fs = [f for e in exps for f in glob.glob(os.path.join(RES, e, "*.csv"))]
    if not fs:
        raise SystemExit(f"no CSV files for {exps} in {os.path.abspath(RES)}")
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def ms(x, nd=3):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "--"
    return f"{x.mean():.{nd}f}" if len(x) == 1 else f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}"


def table(df, methods, rows, metric="AUC", nd=3):
    out = []
    for label, ds in rows:
        out.append([label] + [ms(df[df.dataset.isin(ds) & (df.method == m)][metric], nd) for m in methods])
    return pd.DataFrame(out, columns=["data set"] + methods)


def md(df):
    return df.to_markdown(index=False)


def per_dataset(ds_list, groups):
    return [(d, [d]) for d in ds_list] + groups


def friedman_nemenyi(df, alpha=0.05):
    """Average ranks over blocks (data set x setting; AUROC averaged over seeds) for the methods present in every
    block, Friedman chi-square test and Nemenyi critical difference (Demsar 2006)."""
    from scipy.stats import chi2, studentized_range
    b = df.groupby(["dataset", "setting", "method"]).AUC.mean().unstack()
    b = b.loc[:, b.notna().all()]
    N, k = b.shape
    r = b.rank(axis=1, ascending=False).mean().sort_values()
    x2 = 12 * N / (k * (k + 1)) * (np.sum(r.values ** 2) - k * (k + 1) ** 2 / 4)
    cd = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    return N, k, r, x2, chi2.sf(x2, k - 1), cd


def main():
    L = ["# Result tables of the paper, recomputed from ../results_v3 (mean ± sd over runs)", ""]

    NE = load("NE")
    ME = ["PF-MEF-S", "PF-MEF", "SRLSP", "LDSR", "NCMOD", "HOAD", "SCoNE", "LOF-cat"]
    rows = per_dataset(REAL + SPLIT, [("Mean E-real", REAL), ("Mean E-split", SPLIT), ("Mean E-all", REAL + SPLIT)])
    L += ["## Table 2 - group E, sample-level AUROC", "", md(table(NE, ME, rows)), "",
          "AP over E-all:", "", md(table(NE, ME, [("AP E-all", REAL + SPLIT)], "AP")), "",
          "NCMOD on group E: seeds 0-2 (file NE_NCMOD_from_verb_final_all.csv). LDSR: data sets with n <= 1500 only.", ""]
    E15 = ["PF-MEF-S", "SRLSP", "PF-MEF", "NCMOD", "LOF-cat", "SCoNE", "HOAD", "iForest", "ECOD-max", "COPOD-max", "NC",
           "COPOD-cat", "LOF-max", "ECOD-cat", "kNN-d"]          # every competitor with all 54 blocks (LDSR: 24 blocks)
    N_, k_, r_, x2, pf, cd = friedman_nemenyi(NE[NE.method.isin(E15)])
    L += [f"Section 7.1 - Friedman test on group E: {N_} blocks (data set x setting), {k_} methods; average ranks "
          + ", ".join(f"{m} {v:.2f}" for m, v in r_.items())
          + f". Friedman chi2 = {x2:.1f}, p = {pf:.1e}; Nemenyi critical difference (alpha = 0.05) = {cd:.2f}.", ""]

    N1 = pd.concat([load("N1"), load("DN"), load("DRF")], ignore_index=True)
    MC = ["PF-MEF-S", "PF-MEF", "SRLSP", "NCMOD", "RCPMOD Rw=0.7", "RCPMOD Rw=0.25", "SCoNE", "iForest", "ECOD-max"]
    L += ["## Table 4 - group C, sample-level AUROC", "", md(table(N1, MC, per_dataset(C, [("Mean C", C)]))), "",
          md(table(N1, MC, [("AP C", C)], "AP")), ""]
    MA = ["PF-MEF-S", "PF-MEF", "SRLSP", "LDSR", "NCMOD", "SCoNE", "LOF-cat", "COPOD-max"]
    L += ["## Table 5 - groups A and B, sample-level AUROC", "", md(table(N1, MA, per_dataset(A + B, [("Mean A+B", A + B)]))), "",
          md(table(N1, MA, [("AP A+B", A + B)], "AP")), ""]

    rows = []
    for m in ["PF-MEF-S", "PF-MEF", "SRLSP", "LDSR", "NCMOD", "RCPMOD Rw=0.7", "HOAD", "iForest"]:
        r = [m]
        for ds in (C, A + B):
            sub = N1[(N1.method == m) & N1.dataset.isin(ds)]
            r += [ms(sub[c]) for c in ["AUC_attr", "AUC_class", "AUC_clattr"]]
        rows.append(r)
    L += ["## Table 6 - AUROC by outlier type", "",
          md(pd.DataFrame(rows, columns=["method", "C attr", "C class", "C class-attr", "A+B attr", "A+B class", "A+B class-attr"])), ""]

    N3 = pd.concat([load("N3"), load("DN3"), load("DRF3")], ignore_index=True)
    N3E = load("N3E")
    MM = ["PF-MEF-S", "PF-MEF", "SRLSP", "NCMOD", "RCPMOD Rw=0.7"]
    t7 = table(N3, MM, per_dataset(C, [("Mean C", C)]))
    t7.loc[len(t7)] = ["Mean E"] + [ms(N3E[N3E.method == m]["AUC"]) if m in ("PF-MEF-S", "PF-MEF", "SRLSP") else "--" for m in MM]
    L += ["## Table 7 - missing views (15/30/45 %), sample-level AUROC", "", md(t7), ""]

    L1, L2, L2E, L3 = load("L1"), load("L2"), load("L2E"), load("L3")
    cols = {"L1 A+B": (L1, A + B), "L1 C": (L1, C), "L2 A+B": (L2, A + B), "L2 C": (L2, C),
            "L2 E-real": (L2E, REAL), "L2 E-split": (L2E, SPLIT), "L3 A+B": (L3, A + B)}
    LM = [("PF-MEF-V", "PF-MEF-V (s_ih)"), ("PF-MEF-V rho", "rho^V"), ("PF-MEF", "PF-MEF (frozen)"),
          ("PF r", "e^fz alone"), ("2S max", "max(1-t, rho^V)"), ("SRLSP-view", "SRLSP-view"), ("HOAD-view", "HOAD-view"),
          ("NC-view", "NC-view"), ("CrossPred", "CrossPred"), ("kNN-d view", "kNN-d view"), ("iForest-view", "iForest view")]
    rows = [[lab] + [ms(df[(df.method == m) & df.dataset.isin(ds)]["AUROC"]) for df, ds in cols.values()] for m, lab in LM]
    L += ["## Table 8 - view-level localisation, AUROC over all observed pairs", "",
          md(pd.DataFrame(rows, columns=["method"] + list(cols))), ""]

    DT = load("DT").pivot_table(index="dataset", columns="method", values="sec")
    DL = load("DL")
    rows = []
    for d in C + ["MNIST-10k", "ALOI"]:
        r = [d, ms(N1[(N1.dataset == d) & (N1.method == "PF-MEF-S")].sec, 1), ms(L1[(L1.dataset == d) & (L1.method == "PF-MEF-V")].sec, 1),
             ms(N1[(N1.dataset == d) & (N1.method == "SRLSP")].sec, 1), ms(DL[(DL.dataset == d) & (DL.method == "LDSR")].sec, 0)]
        r += ([f"{DT.loc[d, 'NCMOD']:.0f}", f"{DT.loc[d, 'RCPMOD']:.0f}"] if d in C else
              [ms(N1[(N1.dataset == d) & (N1.method == "NCMOD")].sec, 0), "--"])
        rows.append(r)
    L += ["## Table 9 - run time in seconds (all settings and seeds; NCMOD/RCPMOD on C: one run on an idle machine)", "",
          md(pd.DataFrame(rows, columns=["data set", "PF-MEF-S", "PF-MEF-V", "SRLSP", "LDSR (n=1500)", "NCMOD", "RCPMOD"])), ""]

    AB = [("PF-MEF-S", "PF-MEF-S"), ("S -typicality", "without typicality"), ("S -spectral", "without spectral evidence"),
          ("S -selfrep", "without self-representation evidence"), ("S mean-agg", "mean instead of min over views"),
          ("PF-MEF", "with fuzzy consensus evidence (frozen PF-MEF)"), ("2S max", "max(1-t, rho^S)"),
          ("2S mean", "mean of 1-t and rho^S"), ("2S ranksum", "mean of the ranks"), ("2S 1-t only", "1-t only")]
    rows = [[lab] + [ms(N1[(N1.method == m) & N1.dataset.isin(ds)][k]) for ds in (C, A + B) for k in ("AUC", "AP")] for m, lab in AB]
    L += ["## Table 10 - ablation (AUROC and AP)", "",
          md(pd.DataFrame(rows, columns=["variant", "C AUROC", "C AP", "A+B AUROC", "A+B AP"])), ""]

    # ---- Section 7.4, within a sample
    L += ["## Section 7.4 - within-sample localisation", ""]
    rows = [[lab] + [ms(df[(df.method == m) & df.dataset.isin(ds)]["AUROC_in_outliers"]) for df, ds in
                     [(L1, A + B), (L1, C), (L3, A + B), (L1, list(TWO_VIEW))]] for m, lab in LM]
    L += ["L1 / L3 (column AUROC_in_outliers):", "",
          md(pd.DataFrame(rows, columns=["method", "L1 A+B", "L1 C", "L3 A+B", "L1 two-view sets"])), ""]
    f = os.path.join(RES, "within_sample_L2.csv")
    if os.path.exists(f):
        W = pd.read_csv(f)
        P = W.pivot_table(index=["exp", "dataset", "rate", "seed", "group"], columns="method", values=["AUROC_in", "top1"]).reset_index()
        rng = np.random.default_rng(0)
        rows = []
        for g in ["A+B", "C", "E-real", "E-split"]:
            mk = (P["group"] == g).values
            for b in ["SRLSP-view", "PF-MEF-V", "HOAD-view", "NC-view", "CrossPred", "PF r"]:
                r = [g, b]
                for met in ("AUROC_in", "top1"):
                    d = (P[(met, "PF-MEF-V rho")] - P[(met, b)])[mk].values
                    w, l = int((d > 1e-12).sum()), int((d < -1e-12).sum())
                    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                    p = wilcoxon(d[np.abs(d) > 1e-12], alternative="greater").pvalue if w + l > 5 else np.nan
                    r.append(f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] {w}/{l} p={p:.1e}")
                rows.append(r)
        L += ["L2 / L2E (within_sample_L2.csv, from within_sample_L2.py). rho^V minus competitor: mean [bootstrap 95% CI] "
              "wins/losses, one-sided Wilcoxon (exploratory, not pre-registered):", "",
              md(pd.DataFrame(rows, columns=["group", "vs", "AUROC within sample", "top-1"])), ""]
        W["V2"] = W.dataset.isin(TWO_VIEW)
        rows = [[m] + [ms(W[(W.method == m) & (W.V2 == v)][c]) for v in (True, False) for c in ("AUROC_in", "top1")]
                for m in ["PF-MEF-V rho", "PF r", "NC-view", "HOAD-view", "SRLSP-view", "PF-MEF-V"]]
        L += [md(pd.DataFrame(rows, columns=["method", "two-view AUROC", "two-view top-1", ">=3 views AUROC", ">=3 views top-1"])), ""]
    else:
        L += ["(within_sample_L2.csv not found: run  python within_sample_L2.py  first; it needs the .npz files of L2/L2E)", ""]

    out = os.path.join(RES, "PAPER_TABLES.md")
    open(out, "w", encoding="utf8").write("\n".join(L))
    print("written", os.path.abspath(out))


if __name__ == "__main__":
    main()
