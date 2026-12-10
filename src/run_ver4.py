"""ver4 (direction 1): unsupervised VIEW-LEVEL localisation of corrupted views with the picture-fuzzy triple.

    python run_ver4.py --jobs 6                 # L1-L4 on the 12 held-out datasets, then the summary
    python run_ver4.py --jobs 6 --only L1,L2    # a subset
    python run_ver4.py --summary-only

The PF configuration is the one frozen on the 9 development datasets in ver2 (K' in {K,2K,4K,8K}, k = 10,
Schwaemmle-Jensen m, kNN typicality); nothing is tuned here. Score of (sample i, view h): 1 - mu_ih.
L1  standard MVOD corruption (attribute / class / class-attribute outliers, 6 rate settings, 3 seeds)
L2  mismatched views (one view of 30% / 50% of the samples replaced by another sample's, 3 seeds)
L3  missing views (15 / 30 / 45% of the samples lose views) + MVOD corruption (s1, s4; 3 seeds)
L4  number of views V' (random subsets of views, datasets with >= 4 views; mismatch 30%; 3 subsets x seeds)
Baselines (per (sample, view) scores): SRLSP-view (per-view terms of the official SRLSP score), LDSR-view
(per-view ||Ze^v_i|| + 0.01 ||E^v_i||, n <= 1500), NC-view, kNN-distance per view, cross-view prediction residual
(CrossPred), isolation forest per view. PF ablations: refusal r only, neutrality eta only, single resolution,
cluster term only, local term only.
Metrics: AUROC and average precision over all observed (sample, view) pairs; AUROC inside outlier samples;
Hit@1 for class outliers (top-scored view is a swapped one; chance = floor(V/2)/V).
"""
import os
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import argparse, time, sys, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "ver4")
LDSR_MAX_N = 1500
METHODS = ["PF", "SRLSP-view", "LDSR-view", "CrossPred", "NC-view", "kNN-d view", "iForest-view",
           "PF r only", "PF eta only", "PF single-res", "PF cluster-term", "PF local-term"]


def _metrics(sc, vmask, lab, typ, M=None):
    from sklearn.metrics import roc_auc_score, average_precision_score
    M = np.ones_like(vmask, bool) if M is None else M
    ok = M & ~np.isnan(sc); y = vmask[ok]; s = sc[ok]
    r = dict(AUROC=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
             AP=average_precision_score(y, s) if y.sum() > 0 else np.nan)
    if lab is not None:
        o = (lab == 1)[:, None] & ok; yo = vmask[o]; so = sc[o]
        r["AUROC_in_outliers"] = roc_auc_score(yo, so) if 0 < yo.sum() < len(yo) else np.nan
        cl = np.where(typ == 2)[0]
        if len(cl):
            s2 = np.where(ok[cl], sc[cl], -np.inf); top = s2.argmax(1)
            r["Hit1_class"] = vmask[cl, top].mean()
    return r


def _scores(X, K, s, M=None, with_ldsr=True):
    import mvod_baselines as B
    from pfscore import pf_assess, pf_assess_partial
    from official_ports import srlsp_official, ldsr_official
    from inject import mean_impute
    rk = B.ranknorm; n, V = X[0].shape[0], len(X); S, T = {}, {}
    full = M is None or M.all()
    Xi = X if full else mean_impute(X, M)
    t0 = time.time()
    if full:
        P = pf_assess(X, K, seed=s); T["PF"] = time.time() - t0
        t, r = P["t_k"], P["r"]
        S["PF"] = 1 - P["mu_k"]; S["PF r only"] = r; S["PF eta only"] = P["eta_k"]
        S["PF cluster-term"] = 1 - t * (1 - rk(P["c_ms"])); S["PF local-term"] = 1 - t * (1 - rk(P["l_ms"]))
        t1 = time.time(); P1 = pf_assess(X, K, seed=s, factors=(1,)); T["PF single-res"] = time.time() - t1
        S["PF single-res"] = 1 - P1["mu_k"]
    else:
        P = pf_assess_partial(X, K, M, seed=s); T["PF"] = time.time() - t0
        S["PF"] = 1 - P["mu_k"]; S["PF r only"] = P["r"]; S["PF eta only"] = P["eta_k"]
    for m, f in [("SRLSP-view", lambda: srlsp_official(Xi, 7, 1.0, 1.0, 0.1, per_view=True)),
                 ("CrossPred", lambda: B.crosspred(X, M=M)), ("NC-view", lambda: B.nc_view(Xi)),
                 ("kNN-d view", lambda: np.stack([B.knn(x, 10, return_dist=True)[1][:, -1] for x in Xi], 1)),
                 ("iForest-view", lambda: B.iforest_view(Xi, s))] + \
            ([("LDSR-view", lambda: ldsr_official(Xi, per_view=True))] if with_ldsr and n <= LDSR_MAX_N else []):
        t0 = time.time(); S[m] = np.asarray(f(), float); T[m] = time.time() - t0
    return S, T


def task_L1(name, st, s):
    from data import load
    from inject import mvod_inject, SETTINGS
    X0, y = load(name); K = len(np.unique(y))
    X, lab, vmask, typ = mvod_inject(X0, y, SETTINGS[st], np.random.default_rng(9000 + 100 * s + int(st[1])))
    S, T = _scores(X, K, s)
    return [dict(exp="L1", dataset=name, V=len(X), setting=st, seed=s, method=m, sec=T.get(m, T["PF"]), **_metrics(sc, vmask, lab, typ))
            for m, sc in S.items()]


def task_L2(name, p, s):
    from data import load
    from inject import mismatch
    X0, y = load(name); K = len(np.unique(y))
    X, mask = mismatch(X0, p, np.random.default_rng(4000 + s))
    S, T = _scores(X, K, s, with_ldsr=False)
    return [dict(exp="L2", dataset=name, V=len(X), rate=p, seed=s, method=m, sec=T.get(m, T["PF"]), **_metrics(sc, mask, None, None))
            for m, sc in S.items()]


def task_L3(name, mr, st, s):
    from data import load
    from inject import missing_mask, mvod_inject_partial, SETTINGS
    X0, y = load(name); K = len(np.unique(y)); n, V = len(y), len(X0)
    rng = np.random.default_rng(13000 + 100 * s + 10 * int(round(mr * 100)) + int(st[1]))
    M = missing_mask(n, V, mr, rng)
    X, lab, vmask, typ = mvod_inject_partial(X0, y, SETTINGS[st], M, rng)
    S, T = _scores(X, K, s, M=M, with_ldsr=False)
    return [dict(exp="L3", dataset=name, V=V, missing=mr, setting=st, seed=s, method=m, sec=T.get(m, T["PF"]), **_metrics(sc, vmask, lab, typ, M))
            for m, sc in S.items()]


def task_L4(name, Vp, s):
    from data import load
    from inject import mismatch
    X0, y = load(name); K = len(np.unique(y))
    views = np.sort(np.random.default_rng(17000 + 10 * Vp + s).choice(len(X0), Vp, replace=False))
    X, mask = mismatch([X0[v] for v in views], 0.3, np.random.default_rng(4000 + s))
    S, T = _scores(X, K, s, with_ldsr=False)
    keep = ["PF", "SRLSP-view", "CrossPred", "NC-view", "kNN-d view", "PF r only"]
    return [dict(exp="L4", dataset=name, V=Vp, views=str(views.tolist()), seed=s, method=m, sec=T.get(m, T["PF"]), **_metrics(S[m], mask, None, None))
            for m in keep]


L4_SETS = {"Reuters-1500": [2, 3, 4, 5], "NUS-WIDE": [2, 3, 4, 5], "OutdoorScene": [2, 3, 4], "ORL": [2, 3, 4],
           "ProteinFold": [2, 3, 4, 6, 8, 12]}


def tasks_for(only, ds):
    from inject import SETTINGS
    T = []
    if "L1" in only:
        T += [("L1", d, st, s) for d in ds for st in SETTINGS for s in range(3)]
    if "L2" in only:
        T += [("L2", d, p, s) for d in ds for p in [0.3, 0.5] for s in range(3)]
    if "L3" in only:
        T += [("L3", d, mr, st, s) for d in ds for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    if "L4" in only:
        T += [("L4", d, v, s) for d, vs in L4_SETS.items() if d in ds for v in vs for s in range(3)]
    return T


def fname(t):
    return os.path.join(OUT, "_".join(str(x) for x in t) + ".csv")


def run_task(t):
    rows = {"L1": task_L1, "L2": task_L2, "L3": task_L3, "L4": task_L4}[t[0]](*t[1:])
    pd.DataFrame(rows).to_csv(fname(t), index=False)
    return rows


def friedman_cd(P):
    """average ranks (higher score = better = rank 1), Friedman p, Nemenyi critical difference (alpha = 0.05)."""
    from scipy.stats import friedmanchisquare, studentized_range
    P = P.dropna(axis=1, how="any").dropna(axis=0)
    rk = P.rank(axis=1, ascending=False).mean(); k, N = P.shape[1], P.shape[0]
    p = friedmanchisquare(*[P[c] for c in P]).pvalue if k > 2 else np.nan
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    return rk.sort_values(), p, q * np.sqrt(k * (k + 1) / (6 * N)), N


def summary():
    from scipy.stats import wilcoxon
    fs = [os.path.join(OUT, f) for f in os.listdir(OUT) if f.endswith(".csv")]
    if not fs:
        print("nothing yet"); return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d.to_csv(os.path.join(HERE, "results", "ver4_all.csv"), index=False)
    L = ["# ver4 - localisation of corrupted views (12 data sets)", ""]

    def tab(x, idx, met):
        t = x.groupby(idx + ["method"])[met].mean().unstack(); t = t[[m for m in METHODS if m in t]]
        if len(idx) == 1:
            t.loc["MEAN"] = t.mean()
        return t.round(3).to_markdown()
    for e, key, title in [("L1", ["dataset", "setting", "seed"], "L1 - MVOD protocol"),
                          ("L2", ["dataset", "rate", "seed"], "L2 - mismatched views"),
                          ("L3", ["dataset", "missing", "setting", "seed"], "L3 - missing views")]:
        x = d[d.exp == e]
        if not len(x):
            continue
        L += [f"## {title} ({x.groupby(key).ngroups} task)", ""]
        for met in ["AUROC", "AP"] + (["AUROC_in_outliers", "Hit1_class"] if e != "L2" else []):
            L += [f"### {met}", "", tab(x, ["dataset"], met), ""]
        if e == "L3":
            L += ["### AUROC by missing rate", "", tab(x, ["missing"], "AUROC"), ""]
        P = x.pivot_table(index=key, columns="method", values="AUROC")
        main = P[[m for m in ["PF", "SRLSP-view", "CrossPred", "NC-view", "kNN-d view", "iForest-view"] if m in P]]
        rk, p, cd, N = friedman_cd(main)
        L += [f"Average rank (N = {N}, Friedman p = {p:.2g}, Nemenyi CD = {cd:.3f}): "
              + ", ".join(f"{k} {v:.2f}" for k, v in rk.items()), "",
              "| comparison (AUROC) | wins/losses | mean diff | p |", "| --- | --- | --- | --- |"]
        for b in [m for m in METHODS[1:] if m in P]:
            dd = (P["PF"] - P[b]).dropna()
            if len(dd) > 5 and (dd != 0).any():
                L.append(f"| PF vs {b} | {(dd > 0).sum()}/{(dd < 0).sum()} | {dd.mean():+.4f} | {wilcoxon(dd).pvalue:.2g} |")
        L += ["", "### time (s)", "", tab(x, ["dataset"], "sec"), ""]
    x = d[d.exp == "L4"]
    if len(x):
        L += ["## L4 - number of views (30% mismatch)", "", tab(x, ["dataset", "V"], "AUROC"), "", tab(x, ["V"], "AUROC"), ""]
    open(os.path.join(HERE, "results", "ver4_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    from data import ALL12, ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--only", default="L1,L2,L3,L4"); ap.add_argument("--datasets", default=",".join(ALL12))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if not a.summary_only:
        ds = a.datasets.split(",")
        if any(not os.path.exists(os.path.join(ROOT, x + ".mat")) for x in ds):
            print("Preparing data (get_data.py) ...", flush=True)
            if subprocess.call([sys.executable, os.path.join(HERE, "get_data.py")]) != 0:
                sys.exit("Could not prepare the data.")
        T = [t for t in tasks_for(a.only, ds) if not os.path.exists(fname(t))]
        T.sort(key=lambda t: (t[1] not in ("ALOI", "MNIST-10k", "Scene-15"), t[0]))
        print(f"{len(T)} task(s), {a.jobs} parallel job(s)", flush=True); t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            fut = {ex.submit(run_task, t): t for t in T}
            for i, f in enumerate(as_completed(fut), 1):
                t = fut[f]
                try:
                    f.result(); print(f"[{i}/{len(T)}] {t} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
                except Exception as e:
                    print(f"[{i}/{len(T)}] {t} FAILED: {str(e)[-500:]}", flush=True)
    summary()


if __name__ == "__main__":
    main()
