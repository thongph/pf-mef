"""Picture-fuzzy (sample, view) assessment for corrupted multi-view data.

For every resolution K' in {K, 2K, 4K, 8K} (K' <= n/5) a PF-CoMVC partition is computed (kappa = 0.5,
feature_weight = False, omega = 0, Schwaemmle-Jensen fuzzifier m).  For view h the OWN fuzzy memberships u_i^h
(FCM rule on view-h prototypes) are compared with the consensus of the other views ubar_i^{-h}:
  cluster-level conflict  c_ih = 0.5 || u_i^h - ubar_i^{-h} ||_1
  local refusal           l_ih = 1 - mean_{j in N_h(i)} < ubar_i^{-h}, ubar_j^{-h} >     (N_h: k-NN in view h)
Each is rank-normalised and averaged over K'; their average r_ih in [0,1] is PF-mix (20/11/2026, frozen).

Picture-fuzzy triple (mu, eta, xi), mu + eta + xi = 1:
  t_ih   typicality of x_i^h for view h (possibilistic, Krishnapuram-Keller):
         t_ih = mean_{K'} exp(-dmin_ih / beta_h),  dmin = squared distance to the nearest view-h prototype,
         beta_h = mean_i dmin_ih   (no tuning)
  xi_ih  = t_ih * r_ih          refusal: view h is informative about i, and the other views reject it
  mu_ih  = t_ih * (1 - r_ih)    positive membership: informative and supported
  eta_ih = 1 - t_ih             neutrality: view h carries no usable information about i (atypical)
Scores: (sample, view)  1 - mu_ih ;   sample  1 - mean_h mu_ih  (picture-fuzzy averaging of the positive degree).
"""
import numpy as np
from methods import kmeans_init
from pfcmvc import pfcmvc, fuzzifier_sj, fcm_rule
from mvod_baselines import knn, ranknorm


def sqdist(x, V):
    return np.maximum((x ** 2).sum(1)[:, None] - 2 * x @ V.T + (V ** 2).sum(1)[None], 0)


def resolutions(K, n, factors=(1, 2, 4, 8)):
    return [q for q in [f * K for f in factors] if q <= n // 5] or [K]


def pf_assess(X, K, seed=0, k=10, factors=(1, 2, 4, 8), m=None):
    H, n = len(X), X[0].shape[0]
    m = float(fuzzifier_sj(n, np.mean([x.shape[1] for x in X]))) if m is None else float(m)
    NN, DK = zip(*[knn(X[h], k, return_dist=True) for h in range(H)])
    dk = np.stack([d[:, -1] for d in DK], 1)                       # distance to the k-th neighbour, per view
    t_knn = np.exp(-dk / (dk.mean(0, keepdims=True) + 1e-12))
    cr, lr, tt = [], [], []
    for Kp in resolutions(K, n, factors):
        _, info = pfcmvc(X, Kp, kmeans_init(X, Kp, seed), m=m, feature_weight=False, omega=0.0)
        D = [sqdist(X[h], info["V"][h]) for h in range(H)]
        own = [fcm_rule(D[h], m) for h in range(H)]
        c = np.zeros((n, H)); l = np.zeros((n, H)); t = np.zeros((n, H))
        for h in range(H):
            ub = sum(own[q] for q in range(H) if q != h) / (H - 1)
            c[:, h] = 0.5 * np.abs(own[h] - ub).sum(1)
            l[:, h] = 1 - np.einsum("ik,ijk->i", ub, ub[NN[h]]) / k
            dmin = D[h].min(1)
            t[:, h] = np.exp(-dmin / (dmin.mean() + 1e-12))
        cr.append(ranknorm(c)); lr.append(ranknorm(l)); tt.append(t)
    c_ms, l_ms, t = np.mean(cr, 0), np.mean(lr, 0), np.mean(tt, 0)
    r = 0.5 * (ranknorm(c_ms) + ranknorm(l_ms))
    out = dict(r=r, c_ms=c_ms, l_ms=l_ms)
    for nm, tv in [("p", t), ("k", t_knn)]:
        out["t_" + nm] = tv; out["mu_" + nm] = tv * (1 - r); out["xi_" + nm] = tv * r; out["eta_" + nm] = 1 - tv
    return out


def sample_scores(P):
    """candidate sample-level aggregations (selected on development data only)."""
    o = {"PF-mix(max r)": P["r"].max(1), "PF-mix(mean r)": P["r"].mean(1)}
    for nm in ["p", "k"]:
        o[f"PF[{nm}] 1-mean mu"] = 1 - P["mu_" + nm].mean(1)
        o[f"PF[{nm}] 1-min mu"] = 1 - P["mu_" + nm].min(1)
        o[f"PF[{nm}] eta mean"] = P["eta_" + nm].mean(1)
    return o


def _rank_obs(a, obs):
    """rank-normalise the observed entries of a (n x H); unobserved entries -> nan."""
    out = np.full(a.shape, np.nan); v = a[obs]
    out[obs] = np.argsort(np.argsort(v, kind="stable"), kind="stable") / max(len(v), 1)
    return out


def pf_assess_partial(X, K, delta, seed=0, k=10, factors=(1, 2, 4, 8)):
    """Picture-fuzzy assessment with MISSING views (delta[i, h] = 1 if view h of sample i is observed).
    Identical to pf_assess when delta is all ones (up to tie-breaking). Only observed views are compared:
      ubar_i^{-h} = mean over OBSERVED other views; k-NN and typicality of view h use the samples observing h;
      PF-CoMVC is run with the mask (missing views learn from the observed ones, never teach).
    (i, h) with no other observed view: r_ih = 0.5 (no evidence either way).  Unobserved (i, h): mu = eta = xi = nan.
    Sample score: 1 - mean over observed views of mu_ih."""
    delta = np.asarray(delta, bool); H, n = len(X), X[0].shape[0]
    m = float(fuzzifier_sj(n, np.mean([x.shape[1] for x in X])))
    Xi = []
    for h in range(H):                                   # observed-mean imputation, only for the k-means init
        x = X[h].copy(); x[~delta[:, h]] = X[h][delta[:, h]].mean(0); Xi.append(x)
    NN = {}; dk = np.full((n, H), np.nan)
    for h in range(H):
        o = np.where(delta[:, h])[0]; kk = min(k, len(o) - 1)
        idx, dd = knn(X[h][o], kk, return_dist=True)
        NN[h] = (o, o[idx]); dk[o, h] = dd[:, -1]
    t = np.exp(-dk / (np.nanmean(dk, 0, keepdims=True) + 1e-12))
    cr, lr = [], []
    for Kp in resolutions(K, n, factors):
        _, info = pfcmvc(X, Kp, kmeans_init(Xi, Kp, seed), m=m, feature_weight=False, omega=0.0, delta=delta.astype(float))
        own = [fcm_rule(sqdist(X[h], info["V"][h]), m) for h in range(H)]
        c = np.full((n, H), np.nan); l = np.full((n, H), np.nan)
        for h in range(H):
            oth = [q for q in range(H) if q != h]
            cnt = sum(delta[:, q].astype(float) for q in oth)
            ub = sum(delta[:, q, None] * own[q] for q in oth) / np.maximum(cnt, 1)[:, None]
            o, nbr = NN[h]
            c[o, h] = 0.5 * np.abs(own[h][o] - ub[o]).sum(1)
            l[o, h] = 1 - np.einsum("ik,ijk->i", ub[o], ub[nbr]) / nbr.shape[1]
            none = (cnt == 0) & delta[:, h]
            c[none, h] = np.nan; l[none, h] = np.nan
        ok = delta & ~np.isnan(c)
        cr.append(_rank_obs(c, ok)); lr.append(_rank_obs(l, ok))
    c_ms, l_ms = np.mean(cr, 0), np.mean(lr, 0)
    ok = delta & ~np.isnan(c_ms)
    r = 0.5 * (_rank_obs(c_ms, ok) + _rank_obs(l_ms, ok))
    r[delta & np.isnan(r)] = 0.5
    mu, xi, eta = t * (1 - r), t * r, 1 - t
    for a in (mu, xi, eta, r, t):
        a[~delta] = np.nan
    return dict(r=r, t_k=t, mu_k=mu, xi_k=xi, eta_k=eta, score=1 - np.nanmean(mu, 1), c_ms=c_ms, l_ms=l_ms)


# ---------------------------------------------------------------------------------------------------------------
# PF-MEF: picture-fuzzy MULTI-EVIDENCE fusion (ver_new, frozen on the 9 development datasets on 22/11/2026)
#   t_ih  kNN typicality (as before) -> eta = 1 - t
#   refusal evidence, each rank-calibrated to [0, 1] over all observed (i, h):
#     e1 fuzzy cross-view consensus conflict r_ih of PF (single resolution K' = K)
#     e2 cross-view spectral-embedding disagreement (HOAD-style, per view; m = 10, k = 10)
#     e3 per-view residual of the shared local self-representation (SRLSP-style; k = 7, lambda = 1, gamma = 0.1)
#   rho_ih = (e1 + e2 + e3) / 3 ;  xi = t * rho ;  mu = t * (1 - rho) ;  eta = 1 - t
#   sample score = 1 - min_h mu_ih  (a sample is normal only if every observed view is supported)
# ---------------------------------------------------------------------------------------------------------------
def pf_mef(X, K, seed=0, M=None, use=("pf", "spec", "sr"), typicality=True, agg="min"):
    import mvod_baselines as B
    from official_ports import srlsp_official
    from inject import mean_impute
    n, V = X[0].shape[0], len(X)
    full = M is None or np.asarray(M).all()
    if full:
        P = pf_assess(X, K, seed=seed, factors=(1,)); Xi = X; obs = np.ones((n, V), bool)
    else:
        obs = np.asarray(M, bool); P = pf_assess_partial(X, K, obs, seed=seed, factors=(1,)); Xi = mean_impute(X, obs)
    E = {"pf": P["r"]}
    if "spec" in use:
        E["spec"] = B.hoad(Xi, K, m=10.0, per_view=True)
    if "sr" in use:
        E["sr"] = srlsp_official(Xi, 7, 1.0, 1.0, 0.1, per_view=True)
    ev = [_rank_obs(np.where(obs, E[u], np.nan), obs) for u in use]
    rho = np.mean(ev, 0)
    t = P["t_k"] if typicality else np.where(obs, 1.0, np.nan)
    mu, xi, eta = t * (1 - rho), t * rho, 1 - t
    for a_ in (mu, xi, eta):
        a_[~obs] = np.nan
    score = 1 - (np.nanmin(mu, 1) if agg == "min" else np.nanmean(mu, 1))
    return dict(mu=mu, xi=xi, eta=eta, rho=rho, t=t, score=score)
