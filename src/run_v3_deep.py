"""PF-MEF v3 – competitors that need the user's machine (torch / long CPU runs). PREREG_PFMEF_v3.md section 3.2.
Resumable (results_v3/<exp>/<task>.csv + .npz). Windows-compatible.

    pip install torch                                       # CPU build is enough except for the GPU timing
    python run_v3_deep.py --jobs 4 --only DN,DN3,DL          # NCMOD (A+B+C, missing C), LDSR on C sub-samples
    python run_v3_deep.py --jobs 2 --only DR,DR3             # RCPMOD (official code) on C and on missing-view C
    set MV_DEVICE=cuda  &  python run_v3_deep.py --jobs 1 --only DT     # GPU timing of NCMOD / RCPMOD (Windows cmd)

Experiments (data generators identical to run_v3.py, so scores pair with PF-MEF-S task by task)
  DN   NCMOD (official, full model) on the standard protocol: C and A+B, settings s1-s6, seeds 0-2 (N1 generator)
  DN3  NCMOD on missing-view C (N3 generator; observed-mean-imputed views as for the other competitors)
  DR   RCPMOD (official code) on the standard protocol, C, seeds 0-2 (N1 generator)
  DR3  RCPMOD on missing-view C (N3 generator; RCPMOD receives the mask, as in its own protocol)
  DL   LDSR on C: stratified sub-samples of n = 1500 (sub-sample seeds 0-2), settings s1-s6; on the same data
       PF-MEF-S, PF-MEF (frozen) and SRLSP
  DRF, DRF3  POST-HOC (ADDENDUM 29/11 in PREREG): as DR / DR3, RCPMOD scored with every reconstruction weight Rw used in
       the authors' configs (0.25, 0.5, 0.6, 0.7) from ONE training run. The Scene_15 template has Rw = 0.25, which
       reversed attribute outliers on CiteSeer/Cora/ACM. Main comparison: Rw = 0.7 (largest authors' value, no label
       tuning); best of the four reported only as an optimistic upper bound for RCPMOD.
  DT   wall-clock time of NCMOD and RCPMOD on C (s1, seed 0) on the device given by MV_DEVICE
RCPMOD on data other than its own: config of its Scene_15 entry (its BDGP entry does not run with model.py: key "activations" missing), autoencoder arch [d_v, 1024, 1024, 64] for every view,
input = the injected, preprocessed views min-max scaled to [0, 1] (as RCPMOD's own pipeline does).
"""
import os
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import argparse, time, sys, copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_v3 as R


def _data(kind, name, st, s):
    from data import load
    from inject import mvod_inject, SETTINGS, missing_mask, mvod_inject_partial
    X0, y = load(name); n, V = len(y), len(X0)
    if kind == "std":
        X, lab, vm, typ = mvod_inject(X0, y, SETTINGS[st], np.random.default_rng(9000 + 100 * s + int(st[1])))
        return X, y, lab, typ, None, dict(setting=st)
    mr, st2 = st.split("|"); mr = float(mr)
    rng = np.random.default_rng(15000 + 100 * s + 10 * int(round(mr * 100)) + int(st2[1]))
    M = missing_mask(n, V, mr, rng); X, lab, vm, typ = mvod_inject_partial(X0, y, SETTINGS[st2], M, rng)
    return X, y, lab, typ, M, dict(missing=mr, setting=st2)


def rcpmod_scores(X, y, M, seed, scaling="global", rws=None):
    """scaling: "global" = min-max over the whole view matrix (RCPMOD's own pipeline);
    "feature" = min-max per feature over observed rows (post-hoc variant, ADDENDUM 29/11/2026)."""
    import rcpmod_bench as RB
    sys.path.insert(0, RB.RC)
    from configure import get_default_config
    cfg = copy.deepcopy(get_default_config("Scene_15"))
    for v, x in enumerate(X):
        cfg["Autoencoder"][f"arch{v + 1}"] = [x.shape[1], 1024, 1024, 64]
    cfg["dataset"] = "generic"
    n, V = X[0].shape[0], len(X)
    M = np.ones((n, V), bool) if M is None else M
    if scaling == "feature":
        def mm(a, o):
            lo, hi = a[o].min(0), a[o].max(0)
            return np.clip((a - lo) / np.maximum(hi - lo, 1e-12), 0, 1)
        Xs = [mm(x, M[:, v]) * M[:, v][:, None] for v, x in enumerate(X)]
    else:
        mm = lambda a: (a - a.min()) / (a.max() - a.min() + 1e-12)
        Xs = [mm(x) * M[:, v][:, None] for v, x in enumerate(X)]
    out = np.zeros(n, int)                     # labels are only used by RCPMOD's internal logging
    return RB.run_rcpmod(cfg, Xs, M.astype(int), out, [y] * V, seed, rws=rws)


RW_GRID = (0.25, 0.5, 0.6, 0.7)      # every Rw value in the authors' configuration files (configure.py)


def task(t):
    from inject import mean_impute
    exp, name, st, s = t
    T, S = {}, {}
    if exp in ("DN", "DN3", "DR", "DR3", "DT", "DRF", "DRF3"):
        kind = "miss" if exp.endswith("3") else "std"
        X, y, lab, typ, M, base = _data(kind, name, st, s)
        Xi = X if M is None else mean_impute(X, M)
        if exp in ("DN", "DN3", "DT"):
            from ncmod_wrap import ncmod
            t0 = time.time(); S["NCMOD"] = np.asarray(ncmod(Xi, seed=s, ablation=(1, 1)), float); T["NCMOD"] = time.time() - t0
        if exp in ("DR", "DR3", "DT"):
            t0 = time.time(); S["RCPMOD"] = np.asarray(rcpmod_scores(X, y, M, s + 1), float); T["RCPMOD"] = time.time() - t0
        if exp in ("DRF", "DRF3"):
            t0 = time.time(); RW = rcpmod_scores(X, y, M, s + 1, rws=RW_GRID); sec = time.time() - t0
            for w, sc in RW.items():
                if w == "default":
                    continue
                S[f"RCPMOD Rw={w}"] = np.asarray(sc, float); T[f"RCPMOD Rw={w}"] = sec
        if exp == "DT":
            base["device"] = os.environ.get("MV_DEVICE", "cpu")
    elif exp == "DL":
        from data import load
        from inject import mvod_inject, SETTINGS
        from official_ports import ldsr_official, srlsp_official
        from sklearn.model_selection import train_test_split
        X0, y0 = load(name)
        idx, _ = train_test_split(np.arange(len(y0)), train_size=1500, stratify=y0, random_state=s)
        idx = np.sort(idx); Xs0 = [x[idx] for x in X0]; y = y0[idx]; K = len(np.unique(y))
        X, lab, vm, typ = mvod_inject(Xs0, y, SETTINGS[st], np.random.default_rng(25000 + 100 * s + int(st[1])))
        base = dict(setting=st, subsample=s)
        E, O, TT = R._ours(X, K, s, None, heavy=False)
        S["PF-MEF-S"] = O["S"]["score"]; S["PF-MEF"] = O["frozen"]["score"]
        for m, f in [("SRLSP", lambda: srlsp_official(X, 7, 1.0, 1.0, 0.1)), ("LDSR", lambda: ldsr_official(X))]:
            t0 = time.time(); S[m] = np.asarray(f(), float); T[m] = time.time() - t0
    else:
        raise ValueError(exp)
    rows = R.sample_rows(dict(exp=exp, group=R._grp(name), dataset=name, seed=s, **base), lab, typ, S, T)
    return rows, dict(lab=lab, typ=typ, **{k: np.asarray(v, np.float32) for k, v in S.items()})


def tasks_for(only):
    from data import HELDOUT3, ALL12
    from inject import SETTINGS
    T = []
    if "DN" in only:
        T += [("DN", d, st, s) for d in HELDOUT3 + ALL12 for st in SETTINGS for s in range(3)]
    if "DN3" in only:
        T += [("DN3", d, f"{mr}|{st}", s) for d in HELDOUT3 for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    if "DR" in only:
        T += [("DR", d, st, s) for d in HELDOUT3 for st in SETTINGS for s in range(3)]
    if "DR3" in only:
        T += [("DR3", d, f"{mr}|{st}", s) for d in HELDOUT3 for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    if "DRF" in only:      # post-hoc (ADDENDUM 29/11): RCPMOD with per-feature min-max, same data as DR
        T += [("DRF", d, st, s) for d in HELDOUT3 for st in SETTINGS for s in range(3)]
    if "DRF3" in only:
        T += [("DRF3", d, f"{mr}|{st}", s) for d in HELDOUT3 for mr in [0.15, 0.3, 0.45] for st in ["s1", "s4"] for s in range(3)]
    if "DL" in only:
        T += [("DL", d, st, s) for d in HELDOUT3 for st in SETTINGS for s in range(3)]
    if "DT" in only:
        T += [("DT", d, "s1", 0) for d in HELDOUT3]
    return T


def fname(t):
    tag = os.environ.get("MV_DEVICE", "cpu") if t[0] == "DT" else ""
    return os.path.join(R.OUT, t[0], "_".join(str(x).replace("|", "-") for x in t) + (f"_{tag}" if tag else ""))


def run_task(t):
    rows, npz = task(t)
    np.savez_compressed(fname(t) + ".npz", **npz)
    pd.DataFrame(rows).to_csv(fname(t) + ".csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--only", default="DN,DN3,DL,DR,DR3")
    a = ap.parse_args()
    T = [t for t in tasks_for(a.only.split(",")) if not os.path.exists(fname(t) + ".csv")]
    for e in set(t[0] for t in T):
        os.makedirs(os.path.join(R.OUT, e), exist_ok=True)
    print(f"{len(T)} task(s), {a.jobs} job(s)", flush=True); t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        fut = {ex.submit(run_task, t): t for t in T}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                f.result(); print(f"[{i}/{len(T)}] {fut[f]} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(T)}] {fut[f]} FAILED: {repr(e)[-400:]}", flush=True)


if __name__ == "__main__":
    main()
