"""E6: comparison on the AUTHORS' protocol of RCPMOD (ACM MM 2024, github.com/180400518/RCPMOD).

Data generation is EXACTLY run.py of the official code (same functions, same seeds 1..S, min-max scaling,
get_mask, get_outlier, get_attribute_outlier_rand, get_attr_class_outlier_rand; Scene-15 uses views 0,1 and
LandUse-21 views 1,2 as in their datasets.py). On the same generated data we score:
  RCPMOD   official model and training loop (all view pairs, epochs/hyper-parameters from their configure.py),
           final-epoch score (no label-based model selection), CPU
  PF       ours, missing views handled through the mask (pf_assess_partial)
  SRLSP, SCoNE, NC, iForest, kNN-d   on observed-mean-imputed data (RCPMOD gave its competitors imputed views too)
Before PF / baselines each view is preprocessed as in data.py (z-score -> PCA 50 -> scale) using observed rows.

usage (called by run_ver3.py):  python rcpmod_bench.py --dataset Scene_15 --mr 0.3 --perm 0 --seed 1
"""
import os, sys, types, argparse, copy, random, itertools, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
RC = os.path.join(HERE, "..", "third_party", "rcpmod_official")
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

PERMS = list(itertools.permutations([0.02, 0.05, 0.08], 3))     # (attr, class, attr-class) as in run.py's loops


def _stub_modules():
    """the official code imports tensorboard / munkres only for logging; replace them by no-op stubs."""
    tb = types.ModuleType("torch.utils.tensorboard")

    class _W:
        def __init__(self, *a, **k): pass
        def add_scalar(self, *a, **k): pass
        def close(self): pass
    tb.SummaryWriter = _W
    sys.modules.setdefault("torch.utils.tensorboard", tb)
    mk = types.ModuleType("munkres"); mk.Munkres = object; sys.modules.setdefault("munkres", mk)


def generate(dataset, mr, perm, data_seed):
    """= run.py main() up to the outlier labels (verbatim order of random calls)."""
    sys.path.insert(0, RC)
    from configure import get_default_config
    from datasets import load_data
    from get_mask import get_mask
    from get_outlier import get_attr_class_outlier_rand, get_attribute_outlier_rand, get_outlier
    config = get_default_config(dataset); config["dataset"] = dataset
    saved = sys.path[0]; sys.path[0] = RC                       # load_data reads sys.path[0]/data
    random.seed(0)                                              # (LandUse order sampling happens before seeding)
    X_raw, Y_raw = load_data(config); sys.path[0] = saved
    mm = lambda a: (a - np.min(a)) / (np.max(a) - np.min(a))
    X_raw = [mm(x) for x in X_raw]; num_v = len(X_raw)
    arate, crate, acrate = PERMS[perm]
    np.random.seed(data_seed); random.seed(data_seed + 1)
    Y = copy.deepcopy(Y_raw); X = copy.deepcopy(X_raw)
    mask = get_mask(num_v, X[0].shape[0], mr)
    X, class_lab = get_outlier(X, mask, crate, Y) if crate != 0 else (X, np.zeros(mask.shape[0]))
    X, ac_lab = get_attribute_outlier_rand(X, mask, class_lab.copy(), arate)
    for i in range(num_v):
        X[i] = mm(X[i] * mask[:, i][:, None])
    if acrate != 0:
        X, out = get_attr_class_outlier_rand(X, mask, ac_lab.copy(), acrate, Y)
        for i in range(num_v):
            X[i] = mm(X[i] * mask[:, i][:, None])
    else:
        out = ac_lab.copy()
    return config, X, mask.astype(int), out.astype(int), Y


def run_rcpmod(config, X, mask, out, Y, data_seed, rws=None):
    """rws: optional list of reconstruction weights Rw; then returns {Rw: scores}. RCPMOD's final score is
    Rw * minmax(recon) + minmax(contrastive) (evaluation.cal_final_scores); one training gives every Rw."""
    _stub_modules(); sys.path.insert(0, RC)
    import torch
    from model import RCPMOD
    import logging
    torch.set_num_threads(1)
    logger = logging.getLogger("rcpmod"); logger.disabled = True
    num_v = len(X); C_v = list(itertools.combinations(range(num_v), 2))
    if os.environ.get("RCPMOD_EPOCHS"):                           # smoke tests only
        config["training"]["epoch"] = [int(os.environ["RCPMOD_EPOCHS"])]
    config["print_num"] = config["training"]["epoch"][0]          # evaluate only at the final epoch
    dev = torch.device(os.environ.get("MV_DEVICE", "cpu"))          # v3: optional GPU (timing on the user's machine)
    model = RCPMOD(config, num_v); model.to_device(dev)
    rec = []
    if rws is not None:
        import model as _M
        _orig = _M.cal_final_scores

        def _spy(recon, knn, weight=0.5):
            rec.append((np.asarray(recon.cpu() if hasattr(recon, "cpu") else recon, float).copy(), np.asarray(knn, float).copy()))
            return _orig(recon, knn, weight)
        _M.cal_final_scores = _spy
        allrw = {w: np.zeros((mask.shape[0], len(C_v))) for w in rws}
    allsc = np.zeros((mask.shape[0], len(C_v)))
    cwd = os.getcwd(); tmp = os.path.join(HERE, "results", "_rcpmod_tmp", f"{os.getpid()}", "w")
    os.makedirs(tmp, exist_ok=True); os.chdir(tmp)                # the official code writes ../newlogs, ../Timetest
    try:
        for i, vc in enumerate(C_v):
            opt = torch.optim.Adam(itertools.chain(model.autoencoders[vc[0]].parameters(),
                                                   model.autoencoders[vc[1]].parameters()), lr=config["training"]["lr"][0])
            m = mask[:, vc]; x1 = X[vc[0]] * m[:, 0][:, None]; x2 = X[vc[1]] * m[:, 1][:, None]
            fl = np.where(m.sum(1) != 0)[0]
            m = m[fl]; x1 = torch.tensor(x1[fl], dtype=torch.float64).to(dev); x2 = torch.tensor(x2[fl], dtype=torch.float64).to(dev)
            np.random.seed(data_seed); random.seed(data_seed + 1); torch.manual_seed(data_seed + 2)
            _, sc = model.train(config, logger, x1, x2, torch.from_numpy(m).long().to(dev), opt, dev,
                                out[fl], 0, 0, config["training"]["num_neibs"][0], 0, "", data_seed, Y, vc)
            allsc[fl, i] = sc.detach().cpu().numpy() if hasattr(sc, "detach") else np.asarray(sc)
            if rws is not None:
                from evaluation import cal_final_scores
                r_, k_ = rec[-1]
                for w in rws:
                    allrw[w][fl, i] = cal_final_scores(r_, k_, w)
    finally:
        os.chdir(cwd); shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)
    agg = lambda A: np.array([r[r != 0].mean() if (r != 0).any() else 0 for r in A])
    if rws is not None:
        _M.cal_final_scores = _orig
        out_ = {w: agg(allrw[w]) for w in rws}; out_["default"] = agg(allsc)
        return out_
    return agg(allsc)


def prep_observed(X, mask):
    from data import PCA_DIM
    from sklearn.decomposition import PCA
    out = []
    for h, x in enumerate(X):
        o = mask[:, h] > 0; xo = x[o]; keep = xo.std(0) > 1e-12
        mu, sd = xo[:, keep].mean(0), xo[:, keep].std(0); z = (x[:, keep] - mu) / sd
        if z.shape[1] > PCA_DIM:
            p = PCA(n_components=PCA_DIM, random_state=0).fit(z[o]); z = p.transform(z)
        z = z - z[o].mean(0); z = z / np.sqrt((z[o] ** 2).sum(1).mean() / z.shape[1]); z[~o] = 0
        out.append(z)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--mr", type=float, required=True)
    ap.add_argument("--perm", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--skip-rcpmod", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    from sklearn.metrics import roc_auc_score
    from pfscore import pf_assess_partial
    from inject import mean_impute
    import mvod_baselines as B
    from official_ports import srlsp_official
    config, X, mask, out, Y = generate(a.dataset, a.mr, a.perm, a.seed)
    K = len(np.unique(Y[0])); S, T = {}, {}
    Xp = prep_observed(X, mask); M = mask.astype(bool); Xi = mean_impute(Xp, M)
    for nm, f in [("PF", lambda: pf_assess_partial(Xp, K, M, seed=a.seed)["score"]),
                  ("SRLSP", lambda: srlsp_official(Xi, 7, 1.0, 1.0, 0.1)), ("SCoNE", lambda: B.scone(Xi, 8, 5, seed=a.seed)),
                  ("NC", lambda: B.nc(Xi)), ("iForest", lambda: B.iforest(Xi, a.seed)), ("kNN-d", lambda: B.knn_dist(Xi))]:
        t0 = time.time(); S[nm] = f(); T[nm] = time.time() - t0
    if not a.skip_rcpmod:
        t0 = time.time(); S["RCPMOD"] = run_rcpmod(config, X, mask, out, Y, a.seed); T["RCPMOD"] = time.time() - t0
    at, cl, ac = PERMS[a.perm]
    rows = [dict(exp="E6", dataset=a.dataset, missing=a.mr, attr=at, cls=cl, attrcls=ac, seed=a.seed, method=m,
                 AUC=roc_auc_score(out, s), sec=T[m]) for m, s in S.items()]
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(" ".join(f"{r['method']}={r['AUC']:.3f}" for r in rows))


if __name__ == "__main__":
    main()
