"""PF-MEF v3: two outputs selected by the pre-registered dev rule (PREREG_PFMEF_v3.md, 27/11/2026).

Evidences (each rank-calibrated over observed pairs):
  r1  single-resolution fuzzy consensus conflict (K' = K), cluster + local term  (= e^fz of frozen PF-MEF)
  rM  multi-resolution fuzzy conflict, K' in {K, 2K, 4K, 8K}                      (= "PF r" of the earlier PF)
  sp  per-view cross-view spectral disagreement (HOAD, c = 10, k = 10)
  sr  per-view residual of shared local self-representation (SRLSP, k = 7, lambda = gamma1 = 1, gamma = 0.1)
Sample output (PF-MEF-S): s_i = 1 - min_h t_ih (1 - rho^S_ih)
View output   (PF-MEF-V): triple from rho^V; view score 1 - t (1 - rho^V); hesitation pi (PREREG section 3.5).
The frozen PF-MEF is pf_mef3(..., s_use=V_FROZEN, v_use=V_FROZEN).
"""
import numpy as np
from pfscore import pf_assess, pf_assess_partial, _rank_obs

V_FROZEN = ("r1", "sp", "sr")


def evidences(X, K, seed=0, M=None, need=("r1", "rM", "sp", "sr"), k=10, Kp=None):
    """Kp: number of fuzzy clusters used for the single-resolution term (default K; sensitivity uses others)."""
    import mvod_baselines as B
    from official_ports import srlsp_official
    from inject import mean_impute
    n, V = X[0].shape[0], len(X)
    full = M is None or np.asarray(M).all()
    obs = np.ones((n, V), bool) if full else np.asarray(M, bool)
    Kp = K if Kp is None else Kp
    f = (lambda fac: pf_assess(X, Kp, seed=seed, k=k, factors=fac)) if full else \
        (lambda fac: pf_assess_partial(X, Kp, obs, seed=seed, k=k, factors=fac))
    Xi = X if full else mean_impute(X, obs)
    E = {}
    P1 = f((1,))
    E["t"] = P1["t_k"]
    if "r1" in need:
        E["r1"] = P1["r"]
    if "rM" in need:
        E["rM"] = f((1, 2, 4, 8))["r"]
    if "sp" in need:
        E["sp"] = B.hoad(Xi, K, m=10.0, per_view=True)
    if "sr" in need:
        E["sr"] = srlsp_official(Xi, 7, 1.0, 1.0, 0.1, per_view=True)
    E["obs"] = obs
    return E


def _rho(E, use):
    obs = E["obs"]
    R = np.stack([_rank_obs(np.where(obs, E[u], np.nan), obs) for u in use])
    return R.mean(0), R


def combine(E, s_use=("sp", "sr"), v_use=V_FROZEN, agg="min", typicality=True):
    obs = E["obs"]; n, V = obs.shape
    t = E["t"] if typicality else np.where(obs, 1.0, np.nan)
    rS, _ = _rho(E, s_use)
    muS = t * (1 - rS); muS[~obs] = np.nan
    score = 1 - (np.nanmin(muS, 1) if agg == "min" else np.nanmean(muS, 1))
    rV, R = _rho(E, v_use)
    sd = R.std(0) if len(v_use) > 1 else np.zeros_like(rV)
    Vi = obs.sum(1, keepdims=True)
    miss = 1 - (Vi - 1) / max(V - 1, 1)
    om = np.minimum(1, np.maximum(2 * sd, miss))
    out = dict(score=score, rho=rV, rhoS=rS, t=t, eta=1 - t,
               mu=t * (1 - om) * (1 - rV), xi=t * (1 - om) * rV, pi=t * om,
               view=1 - t * (1 - rV))
    for kk in ("rho", "rhoS", "t", "eta", "mu", "xi", "pi", "view"):
        out[kk] = np.where(obs, out[kk], np.nan)
    return out


def pf_mef3(X, K, seed=0, M=None, s_use=("sp", "sr"), v_use=V_FROZEN, **kw):
    E = evidences(X, K, seed, M, need=tuple(set(s_use) | set(v_use)), **kw)
    return combine(E, s_use, v_use)
