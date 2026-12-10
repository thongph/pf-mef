"""PF-MEF v3 – experiments of PREREG_PFMEF_v3.md (sections 3.1, 3.2 PyOD, 3.3 classical part, 3.4-3.8).
Resumable: one CSV (+ one NPZ of raw scores) per task in results_v3/<exp>/.  Windows-compatible.

    python run_v3.py --jobs 6                         # everything
    python run_v3.py --jobs 6 --only N1,N3            # subset of experiments
    python run_v3.py --jobs 2 --skip ALOI,MNIST-10k   # (cloud) skip heavy datasets
    python run_v3.py --summary-only

Experiments
  N1   standard MVOD, sample level. C seeds 0-4, A+B seeds 0-2 (same generator as ver_new N1 -> paired with it).
  N3   missing views on C (15/30/45 %, s1/s4, seeds 0-2; generator of ver_new N3).
  NL   contamination 5 % total (6 permutations of 1/1.5/2.5 %), C + A+B, seeds 0-2.
  NH   contamination 30 % total (6 permutations of 4/10/16 %), C + A+B, seeds 0-2.
  L1   view localisation, standard MVOD, A+B (generator of ver4 L1) + C (seeds 0-2).
  L2   mismatched views 5/10/30/50 %, A+B + C, seeds 0-2 (30/50 % = generator of ver4 L2).
  L3   missing views + MVOD, A+B (generator of ver4 L3).
  SE   sensitivity of PF-MEF-S / -V (k, kappa, PCA, m, K'), C + B, s1/s4, seeds 0-4.
"""
import os
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import argparse, time, sys, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PFMEF_RESULTS") or os.path.join(HERE, "..", "results_v3")  # PFMEF_RESULTS overrides the results folder
S_USE, V_USE, F_USE = ("sp", "sr"), ("rM", "sp", "sr"), ("r1", "sp", "sr")
LDSR_MAX_N = 1500
LOW = list(itertools.permutations((0.01, 0.015, 0.025)))
HIGH = list(itertools.permutations((0.04, 0.10, 0.16)))


# ----------------------------------------------------------------------------------------------- metrics
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(s); y, s = y[ok], s[ok]
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def ap(y, s):
    from sklearn.metrics import average_precision_score
    ok = ~np.isnan(s); y, s = y[ok], s[ok]
    return average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan


def sample_rows(base, lab, typ, S, T):
    out = []
    for m, sc in S.items():
        r = dict(base, method=m, AUC=auc(lab, sc), AP=ap(lab, sc), sec=T.get(m, np.nan))
        for ty, nm in [(1, "AUC_attr"), (2, "AUC_class"), (3, "AUC_clattr")]:
            sel = (typ == 0) | (typ == ty); r[nm] = auc((typ[sel] == ty).astype(int), sc[sel])
        out.append(r)
    return out


def view_rows(base, vmask, lab, M, S, T):
    out = []
    M = np.ones_like(vmask, bool) if M is None else M
    for m, sc in S.items():
        ok = M & ~np.isnan(sc)
        r = dict(base, method=m, AUROC=auc(vmask[ok].astype(int), sc[ok]), AP=ap(vmask[ok].astype(int), sc[ok]), sec=T.get(m, np.nan))
        if lab is not None:
            o = (lab == 1)[:, None] & ok
            r["AUROC_in_outliers"] = auc(vmask[o].astype(int), sc[o])
        out.append(r)
    return out


def pair_type(X0, X, vmask):
    """0 clean, 1 uninformative (random values), 2 swapped (equals another sample's original view)."""
    pt = np.zeros(vmask.shape, int)
    for h in range(len(X)):
        rows = {X0[h][j].tobytes(): j for j in range(X0[h].shape[0])}
        for i in np.where(vmask[:, h])[0]:
            j = rows.get(X[h][i].tobytes())
            pt[i, h] = 2 if (j is not None and j != i) else 1
    return pt


# ----------------------------------------------------------------------------------------------- scores
def _ours(X, K, s, M, heavy=True):
    """PF-MEF frozen, PF-MEF-S, PF-MEF-V (+ old PF from rM) and no-PFS two-score baselines."""
    from pfmef3 import evidences, combine
    from pfscore import pf_assess, _rank_obs
    from inject import mean_impute
    import mvod_baselines as B
    from official_ports import srlsp_official
    n, V = X[0].shape[0], len(X)
    full = M is None or np.asarray(M).all()
    obs = np.ones((n, V), bool) if full else np.asarray(M, bool)
    Xi = X if full else mean_impute(X, obs)
    E, T = {"obs": obs}, {}
    from pfscore import pf_assess_partial
    f = (lambda fac: pf_assess(X, K, seed=s, factors=fac)) if full else (lambda fac: pf_assess_partial(X, K, obs, seed=s, factors=fac))
    t0 = time.time(); P1 = f((1,)); T["r1"] = time.time() - t0; E["t"] = P1["t_k"]; E["r1"] = P1["r"]
    t0 = time.time(); E["sp"] = B.hoad(Xi, K, m=10.0, per_view=True); T["sp"] = time.time() - t0
    t0 = time.time(); E["sr"] = srlsp_official(Xi, 7, 1.0, 1.0, 0.1, per_view=True); T["sr"] = time.time() - t0
    if heavy:
        t0 = time.time(); E["rM"] = f((1, 2, 4, 8))["r"]; T["rM"] = time.time() - t0
    out = {"frozen": combine(E, F_USE, F_USE), "S": combine(E, S_USE, S_USE)}
    if heavy:
        out["V"] = combine(E, S_USE, V_USE)
    return E, out, T


def task_sample(exp, name, st, s):
    from data import load, HELDOUT3
    from inject import mvod_inject, SETTINGS, missing_mask, mvod_inject_partial, mean_impute
    import mvod_baselines as B
    from official_ports import srlsp_official, ldsr_official
    X0, y = load(name); K = len(np.unique(y)); n, V = len(y), len(X0); M = None
    if exp in ("N1", "NE"):
        rb = 9000 if exp == "N1" else 41000          # NE = stage E of ver_b/run_final.py (same data as PF-RSR paper)
        X, lab, vmask, typ = mvod_inject(X0, y, SETTINGS[st], np.random.default_rng(rb + 100 * s + int(st[1])))
        base = dict(setting=st)
    elif exp in ("NL", "NH"):
        rates = (LOW if exp == "NL" else HIGH)[int(st[1]) - 1]
        X, lab, vmask, typ = mvod_inject(X0, y, rates, np.random.default_rng(21000 + 1000 * (exp == "NH") + 100 * s + int(st[1])))
        base = dict(setting=st)
    else:   # N3 / N3E: st = "mr|setting"  (N3E = stage B4 of ver_b/run_final.py: same generator)
        mr, st2 = st.split("|"); mr = float(mr)
        rng = np.random.default_rng(15000 + 100 * s + 10 * int(round(mr * 100)) + int(st2[1]))
        M = missing_mask(n, V, mr, rng); X, lab, vmask, typ = mvod_inject_partial(X0, y, SETTINGS[st2], M, rng)
        base = dict(missing=mr, setting=st2)
    Xi = X if M is None else mean_impute(X, M)
    E, O, TT = _ours(X, K, s, M, heavy=False)
    S, T = {}, {}
    S["PF-MEF"] = O["frozen"]["score"]; T["PF-MEF"] = TT["r1"] + TT["sp"] + TT["sr"]
    S["PF-MEF-S"] = O["S"]["score"]; T["PF-MEF-S"] = TT["r1"] + TT["sp"] + TT["sr"]   # t comes with the r1 call
    from pfmef3 import combine
    for nm, kw in [("S -typicality", dict(typicality=False)), ("S mean-agg", dict(agg="mean")),
                   ("S -spectral", dict(s_use=("sr",), v_use=("sr",))), ("S -selfrep", dict(s_use=("sp",), v_use=("sp",))),
                   ("S +fuzzy (=frozen)", None)]:
        if kw is None:
            continue
        kw2 = dict(s_use=S_USE, v_use=S_USE); kw2.update(kw); S[nm] = combine(E, **kw2)["score"]
    # no-PFS two-score baselines (same t and rho^S)
    t, rS = O["S"]["t"], O["S"]["rhoS"]
    from pfscore import _rank_obs
    obs = E["obs"]; rt = _rank_obs(np.where(obs, 1 - t, np.nan), obs)
    for nm, v in [("2S max", np.fmax(1 - t, rS)), ("2S mean", 0.5 * (1 - t + rS)), ("2S ranksum", 0.5 * (rt + rS)),
                  ("2S 1-t only", 1 - t), ("2S rho only", rS)]:
        S[nm] = np.nanmax(np.where(obs, v, np.nan), 1)
    for m, f in [("SRLSP", lambda: srlsp_official(Xi, 7, 1.0, 1.0, 0.1)), ("HOAD", lambda: B.hoad(Xi, K, m=10.0)),
                 ("SCoNE", lambda: B.scone(Xi, 8, 5, seed=s)), ("NC", lambda: B.nc(Xi)), ("iForest", lambda: B.iforest(Xi, s)),
                 ("kNN-d", lambda: B.knn_dist(Xi))] + _pyod(Xi, s) + \
            ([("LDSR", lambda: ldsr_official(Xi))] if (exp in ("N1", "NE") and n <= LDSR_MAX_N) else []):
        t0 = time.time(); S[m] = np.asarray(f(), float); T[m] = time.time() - t0
    grp = _grp(name)
    rows = sample_rows(dict(exp=exp, group=grp, dataset=name, seed=s, n=n, V=V, **base), lab, typ, S, T)
    return rows, dict(lab=lab, typ=typ, **{k: np.asarray(v, np.float32) for k, v in S.items()})


def _pyod(Xi, s):
    def run(cls, x, **kw):
        from pyod.models.lof import LOF
        from pyod.models.ecod import ECOD
        from pyod.models.copod import COPOD
        C = dict(LOF=LOF, ECOD=ECOD, COPOD=COPOD)[cls]
        mdl = C(**kw); mdl.fit(x); return mdl.decision_scores_
    cat = lambda: np.hstack(Xi)
    rk = lambda a: (np.argsort(np.argsort(a)) / len(a))
    out = []
    for cls, kw in [("LOF", dict(n_neighbors=20)), ("ECOD", {}), ("COPOD", {})]:
        out.append((f"{cls}-cat", lambda cls=cls, kw=kw: run(cls, cat(), **kw)))
        out.append((f"{cls}-max", lambda cls=cls, kw=kw: np.max([rk(run(cls, x, **kw)) for x in Xi], 0)))
    return out


def _grp(name):
    from data import HELDOUT3
    return "C" if name in HELDOUT3 else ("E-real" if name in E_REAL else ("E-split" if name in E_SPLIT else "AB"))


E_REAL = ["COIL20-MV", "Fashion-MV", "KMNIST-MV", "USPS-MV", "NG5-MV"]
E_SPLIT = ["Yeast", "Ecoli", "PenDigits", "Waveform"]


def task_view(exp, name, st, s):
    from data import load, HELDOUT3
    from inject import mvod_inject, mismatch, SETTINGS, missing_mask, mvod_inject_partial, mean_impute
    import mvod_baselines as B
    from official_ports import srlsp_official, ldsr_official
    from pfscore import _rank_obs
    X0, y = load(name); K = len(np.unique(y)); n, V = len(y), len(X0); M = None; lab = typ = None
    if exp in ("L2E",):
        exp = "L2"
    if exp == "L1":
        X, lab, vmask, typ = mvod_inject(X0, y, SETTINGS[st], np.random.default_rng(9000 + 100 * s + int(st[1]))); base = dict(setting=st)
    elif exp == "L2":
        p = float(st); X, vmask = mismatch(X0, p, np.random.default_rng(4000 + s) if p in (0.3, 0.5) else np.random.default_rng(23000 + 100 * s + int(p * 100)))
        base = dict(rate=p)
    else:
        mr, st2 = st.split("|"); mr = float(mr)
        rng = np.random.default_rng(13000 + 100 * s + 10 * int(round(mr * 100)) + int(st2[1]))
        M = missing_mask(n, V, mr, rng); X, lab, vmask, typ = mvod_inject_partial(X0, y, SETTINGS[st2], M, rng)
        base = dict(missing=mr, setting=st2)
    Xi = X if M is None else mean_impute(X, M)
    E, O, TT = _ours(X, K, s, M, heavy=True)
    obs = E["obs"]; S, T = {}, {}
    oV, oF = O["V"], O["frozen"]
    S["PF-MEF-V"] = oV["view"]; S["PF-MEF-V rho"] = oV["rho"]; T["PF-MEF-V"] = TT["r1"] + TT["rM"] + TT["sp"] + TT["sr"]
    S["PF-MEF"] = oF["view"]; S["PF-MEF rho"] = oF["rho"]; T["PF-MEF"] = TT["r1"] + TT["sp"] + TT["sr"]
    rk = lambda a: _rank_obs(np.where(obs, a, np.nan), obs)
    S["PF (1-mu)"] = np.where(obs, 1 - E["t"] * (1 - E["rM"]), np.nan); S["PF r"] = np.where(obs, E["rM"], np.nan)
    S["HOAD-view"] = np.where(obs, E["sp"], np.nan); T["HOAD-view"] = TT["sp"]
    S["SRLSP-view"] = np.where(obs, E["sr"], np.nan); T["SRLSP-view"] = TT["sr"]
    t, rV = oV["t"], oV["rho"]
    for nm, v in [("2S max", np.fmax(1 - t, rV)), ("2S mean", 0.5 * (1 - t + rV)), ("2S ranksum", 0.5 * (rk(1 - t) + rV)),
                  ("2S 1-t only", 1 - t)]:
        S[nm] = v
    for m, f in [("CrossPred", lambda: B.crosspred(X, M=M)), ("NC-view", lambda: B.nc_view(Xi)),
                 ("kNN-d view", lambda: np.stack([B.knn(x, 10, return_dist=True)[1][:, -1] for x in Xi], 1)),
                 ("iForest-view", lambda: B.iforest_view(Xi, s))] + \
            ([("LDSR-view", lambda: ldsr_official(Xi, per_view=True))] if (exp == "L1" and n <= LDSR_MAX_N) else []):
        t0 = time.time(); S[m] = np.where(obs, np.asarray(f(), float), np.nan); T[m] = time.time() - t0
    grp = _grp(name)
    rows = view_rows(dict(exp=exp, group=grp, dataset=name, seed=s, n=n, V=V, **base), vmask, lab, M, S, T)
    pt = pair_type(X0, X, vmask) if exp == "L1" else vmask.astype(int) * 2
    npz = dict(vmask=vmask, obs=obs, ptype=pt, eta=oV["eta"], xi=oV["xi"], pi=oV["pi"], mu=oV["mu"],
               lab=(lab if lab is not None else np.zeros(n, int)), **{k: np.asarray(v, np.float32) for k, v in S.items()})
    return rows, npz


def eigengap_K(X, kmax=50):
    """number of clusters by the eigengap of the normalised kNN graph of the concatenated views."""
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    import mvod_baselines as B
    x = np.hstack(X); n = x.shape[0]; k = 10
    nn = B.knn(x, k)
    W = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), nn.ravel())), shape=(n, n)); W = ((W + W.T) > 0).astype(float)
    d = np.asarray(W.sum(1)).ravel(); Dm = sp.diags(1 / np.sqrt(d))
    L = Dm @ W @ Dm
    m = min(kmax + 1, n - 2)
    ev = np.sort(np.real(sla.eigsh(L, k=m, which="LA", return_eigenvectors=False)))[::-1]
    gaps = ev[1:m - 1] - ev[2:m]     # gap after the j-th eigenvalue (j = 2..)
    return int(np.argmax(gaps) + 2)


def task_sens(exp, name, st, s, var):
    """var like 'k=5', 'kappa=0.3', 'pca=20', 'm=1.5', 'Kp=0.5', 'Kp=eig'. One dataset, MVOD setting st."""
    import data as D
    import pfscore
    from inject import mvod_inject, SETTINGS
    from pfmef3 import combine
    key, val = var.split("=")
    if key == "pca":
        X0r, y = D.load_raw(name); X0 = [D.preprocess_view(x, pca_dim=int(val)) for x in X0r]
    else:
        X0, y = D.load(name)
    K = len(np.unique(y)); n, V = len(y), len(X0)
    X, lab, vmask, typ = mvod_inject(X0, y, SETTINGS[st], np.random.default_rng(9000 + 100 * s + int(st[1])))
    import mvod_baselines as B
    from official_ports import srlsp_official
    k = int(val) if key == "k" else 10
    Kp = K
    if key == "Kp":
        Kp = eigengap_K(X) if val == "eig" else max(2, int(round(float(val) * K)))
    orig = pfscore.pfcmvc
    if key == "kappa":
        import functools
        pfscore.pfcmvc = functools.partial(orig, kappa=float(val))
    try:
        m = float(val) if key == "m" else None
        P1 = pfscore.pf_assess(X, Kp, seed=s, k=k, factors=(1,), m=m)
        PM = pfscore.pf_assess(X, Kp, seed=s, k=k, factors=(1, 2, 4, 8), m=m)
    finally:
        pfscore.pfcmvc = orig
    E = dict(obs=np.ones((n, V), bool), t=P1["t_k"], r1=P1["r"], rM=PM["r"],
             sp=B.hoad(X, Kp, k=k, m=10.0, per_view=True), sr=srlsp_official(X, 7, 1.0, 1.0, 0.1, per_view=True))
    oS, oV = combine(E, S_USE, S_USE), combine(E, S_USE, V_USE)
    r = dict(exp="SE", dataset=name, setting=st, seed=s, var=var, Kp=Kp, K=K,
             AUC_S=auc(lab, oS["score"]), AP_S=ap(lab, oS["score"]),
             AUROC_V=auc(vmask.ravel().astype(int), oV["view"].ravel()), AP_V=ap(vmask.ravel().astype(int), oV["view"].ravel()))
    return [r], None


SENS_VARS = ["base=0", "k=5", "k=20", "kappa=0.3", "kappa=0.7", "pca=20", "pca=100", "m=1.5", "m=2",
             "Kp=0.5", "Kp=0.75", "Kp=1.5", "Kp=2", "Kp=eig"]


def tasks_for(only, skip):
    from data import HELDOUT3, ALL12, HELDOUT2
    from inject import SETTINGS
    T = []
    if "N1" in only:
        T += [("N1", d, st, s) for d in HELDOUT3 for st in SETTINGS for s in range(5)]
        T += [("N1", d, st, s) for d in ALL12 for st in SETTINGS for s in range(3)]
    if "N3" in only:
        T += [("N3", d, f"{mr}|{st}", s) for d in HELDOUT3 for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    for e in ("NL", "NH"):
        if e in only:
            T += [(e, d, st, s) for d in HELDOUT3 + ALL12 for st in SETTINGS for s in range(3)]
    if "L1" in only:
        T += [("L1", d, st, s) for d in ALL12 + HELDOUT3 for st in SETTINGS for s in range(3)]
    if "L2" in only:
        T += [("L2", d, str(p), s) for d in ALL12 + HELDOUT3 for p in [0.05, 0.1, 0.3, 0.5] for s in range(3)]
    if "L3" in only:
        T += [("L3", d, f"{mr}|{st}", s) for d in ALL12 for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    if "NE" in only:
        T += [("NE", d, st, s) for d in E_REAL + E_SPLIT for st in SETTINGS for s in range(5)]
    if "N3E" in only:
        T += [("N3E", d, f"{mr}|{st}", s) for d in E_REAL + E_SPLIT for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    if "L2E" in only:
        T += [("L2E", d, str(p), s) for d in E_REAL + E_SPLIT for p in [0.3, 0.5] for s in range(3)]
    if "SE" in only:
        T += [("SE", d, st, s, v) for d in HELDOUT3 + HELDOUT2 for st in ["s1", "s4"] for s in range(5) for v in SENS_VARS]
    return [t for t in T if t[1] not in skip]


def fname(t):
    return os.path.join(OUT, t[0], "_".join(str(x).replace("|", "-").replace("=", "") for x in t))


def run_task(t):
    os.makedirs(os.path.join(OUT, t[0]), exist_ok=True)
    f = {"N1": task_sample, "N3": task_sample, "NL": task_sample, "NH": task_sample, "NE": task_sample, "N3E": task_sample,
         "L1": task_view, "L2": task_view, "L3": task_view, "L2E": task_view, "SE": task_sens}[t[0]]
    rows, npz = f(*t)
    if npz is not None:
        np.savez_compressed(fname(t) + ".npz", **npz)
    pd.DataFrame(rows).to_csv(fname(t) + ".csv", index=False)
    return t


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap_.add_argument("--only", default="NE,N3E,L2E,N1,N3,NL,NH,L1,L2,L3,SE")
    ap_.add_argument("--skip", default="")
    ap_.add_argument("--max-minutes", type=float, default=1e9)
    ap_.add_argument("--e-data", default="", help="folder with the group-E .mat files; copied into ./data")
    a = ap_.parse_args()
    if a.e_data:
        import shutil
        from data import ROOT
        for nm in E_REAL + E_SPLIT:
            src = os.path.join(a.e_data, nm + ".mat")
            if os.path.exists(src) and not os.path.exists(os.path.join(ROOT, nm + ".mat")):
                shutil.copy(src, os.path.join(ROOT, nm + ".mat"))
    skip = set(x for x in a.skip.split(",") if x)
    T = [t for t in tasks_for(a.only.split(","), skip) if not os.path.exists(fname(t) + ".csv")]
    from data import ROOT
    missing = sorted({t[1] for t in T if not os.path.exists(os.path.join(ROOT, t[1] + ".mat"))})
    if missing:
        print("MISSING DATA - the following files were not found in " + os.path.abspath(ROOT) + ":")
        for m in missing:
            print("   " + m + ".mat")
        E = [m for m in missing if m in E_REAL + E_SPLIT]
        if E:
            print("-> Group E: run  python get_data_E.py  (builds the 9 sets), or copy the 9 .mat files into the folder above, or rerun with")
            print("   --e-data <folder that holds the group-E .mat files>")
        if len(E) < len(missing):
            print("-> Other sets: run  python get_data.py  (downloads them from GitHub and checks SHA-256).")
        sys.exit(1)
    for e in set(t[0] for t in T):
        os.makedirs(os.path.join(OUT, e), exist_ok=True)
    heavy = ("ALOI", "MNIST-10k", "Scene-15", "Reuters-1500")
    T.sort(key=lambda t: (t[1] not in heavy, t[0]))
    print(f"{len(T)} task(s), {a.jobs} job(s)", flush=True); t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        fut = {ex.submit(run_task, t): t for t in T}
        for i, f in enumerate(as_completed(fut), 1):
            t = fut[f]
            try:
                f.result(); print(f"[{i}/{len(T)}] {t} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(T)}] {t} FAILED: {repr(e)[-400:]}", flush=True)
            if (time.time() - t0) / 60 > a.max_minutes:
                print("time limit reached; remaining tasks resume next run", flush=True)
                for g in fut:
                    g.cancel()
                break


if __name__ == "__main__":
    main()
