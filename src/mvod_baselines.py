"""Re-implemented multi-view outlier detection (MVOD) baselines (NumPy/SciPy/sklearn, CPU).
All return a SAMPLE-level score (higher = more outlying).

HOAD   Gao et al., ICDM 2011 (horizontal anomaly detection): graph over n*V nodes = per-view kNN graphs on the
       diagonal blocks + coupling weight m between the copies of the same sample; spectral embedding (K leading
       eigenvectors of the normalised affinity); score = mean over view pairs of 1 - cos(z_i^v, z_i^w).
LDSR   Li et al., AAAI 2018: min ||Zc||_* + a sum_v ||Zr^v||_21 + b sum_v ||E^v||_21,
       s.t. X^v = X^v Zc + X^v Zr^v + E^v (X^v: d x n). Inexact ALM (Zr^v by one linearised proximal step);
       score s_i = sum_v ||Zr^v_{:,i}||^2 + lam sum_v ||E^v_{:,i}||^2 (paper defaults a = b = 1, lam = 0.1).
       Memory/time O(n^2) / O(n^3) per iteration -> used for n <= LDSR_MAX_N only.
SCoNE  Xu et al., AAAI 2026 (Spherical Consistent Neighbourhoods Ensemble): t subsamples of psi points; radius of
       each sampled point = distance to its nearest other sampled point in that view; x is covered by s_i if, in
       EVERY view, s_i is among the k nearest sampled points of x and ||x - s_i|| <= r_i; score = -mean coverage.
NC     neighbourhood consensus (the consensus term of NCMOD, Cheng et al., AAAI 2021, without its autoencoders):
       mean over view pairs of 1 - |N_v(i) ∩ N_w(i)| / k.
kNN-d  mean over views of the (rank-normalised) distance to the k-th neighbour (single-view outlyingness).
iForest  Liu et al. 2008 on the concatenated views.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.ensemble import IsolationForest

LDSR_MAX_N = 3000


def knn(x, k, chunk=1000, return_dist=False):
    n = x.shape[0]; sq = (x ** 2).sum(1); idx = np.empty((n, k), int); dist = np.empty((n, k))
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        d = np.maximum(sq[a:b, None] - 2 * x[a:b] @ x.T + sq[None], 0)
        d[np.arange(b - a), np.arange(a, b)] = np.inf
        p = np.argpartition(d, k, 1)[:, :k]
        dd = np.take_along_axis(d, p, 1); o = np.argsort(dd, 1)
        idx[a:b] = np.take_along_axis(p, o, 1); dist[a:b] = np.sqrt(np.take_along_axis(dd, o, 1))
    return (idx, dist) if return_dist else idx


def ranknorm(a):
    return np.argsort(np.argsort(a.ravel(), kind="stable"), kind="stable").reshape(a.shape) / a.size


def hoad(X, K, k=10, m=1.0, per_view=False, nn_list=None):
    """nn_list: optional precomputed k-NN index arrays (one n x >=k array per view) – identical result, no recomputation."""
    V, n = len(X), X[0].shape[0]
    rows, cols, vals = [], [], []
    for v in range(V):
        nn = knn(X[v], k) if nn_list is None or nn_list[v] is None else nn_list[v][:, :k]; r = np.repeat(np.arange(n), k) + v * n; c = nn.ravel() + v * n
        rows += [r, c]; cols += [c, r]; vals += [np.ones(n * k)] * 2
    for v in range(V):
        for w in range(v + 1, V):
            a = np.arange(n) + v * n; b = np.arange(n) + w * n
            rows += [a, b]; cols += [b, a]; vals += [np.full(n, m)] * 2
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * V, n * V)).tocsr()
    A.data = np.minimum(A.data, max(m, 1.0))
    d = np.asarray(A.sum(1)).ravel() + 1e-12
    L = diags(1 / np.sqrt(d)) @ A @ diags(1 / np.sqrt(d))
    # deterministic Lanczos start (24/11/2026): ARPACK's default random v0 made results differ across platforms
    _, Z = eigsh(L, k=min(K, n * V - 2), which="LA", v0=np.random.default_rng(0).standard_normal(L.shape[0]))
    Z = Z * np.sign(Z.sum(0, keepdims=True) + 1e-300)            # fix the arbitrary sign of each eigenvector
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    Zs = [Z[v * n:(v + 1) * n] for v in range(V)]
    if per_view:   # (sample, view): mean over the other views of 1 - cos(z_i^v, z_i^w)
        S = np.zeros((n, V))
        for v in range(V):
            for w in range(V):
                if w != v:
                    S[:, v] += (1 - (Zs[v] * Zs[w]).sum(1)) / (V - 1)
        return S
    s = np.zeros(n); c = 0
    for v in range(V):
        for w in range(v + 1, V):
            s += 1 - (Zs[v] * Zs[w]).sum(1); c += 1
    return s / c


def _l21(M, t):
    nrm = np.linalg.norm(M, axis=0)
    return M * np.maximum(1 - t / (nrm + 1e-12), 0)


def ldsr(X, a=1.0, b=1.0, lam=0.1, iters=100, rho=1.3, mu=1e-4, mu_max=1e10, tol=1e-6):
    n = X[0].shape[0]
    if n > LDSR_MAX_N:
        return None
    Xs = [x.T for x in X]; V = len(Xs)
    G = [x.T @ x for x in Xs]; Gs = sum(G); I = np.eye(n)
    Zc = np.zeros((n, n)); J = np.zeros((n, n)); W = np.zeros((n, n))
    Zr = [np.zeros((n, n)) for _ in range(V)]; E = [np.zeros_like(x) for x in Xs]; Y = [np.zeros_like(x) for x in Xs]
    eta = [np.linalg.norm(x, 2) ** 2 + 1e-12 for x in Xs]
    Ainv = np.linalg.inv(Gs + I)
    for it in range(iters):
        U, sv, Vt = np.linalg.svd(Zc + W / mu, full_matrices=False)
        J = (U * np.maximum(sv - 1 / mu, 0)) @ Vt
        rhs = sum(Xs[v].T @ (Xs[v] - Xs[v] @ Zr[v] - E[v] + Y[v] / mu) for v in range(V)) + J - W / mu
        Zc = Ainv @ rhs
        err = 0.0
        for v in range(V):
            P = Xs[v] - Xs[v] @ Zc - E[v] + Y[v] / mu
            g = Xs[v].T @ (Xs[v] @ Zr[v] - P)
            Zr[v] = _l21(Zr[v] - g / eta[v], a / (mu * eta[v]))
            E[v] = _l21(Xs[v] - Xs[v] @ Zc - Xs[v] @ Zr[v] + Y[v] / mu, b / mu)
            R = Xs[v] - Xs[v] @ Zc - Xs[v] @ Zr[v] - E[v]
            Y[v] = Y[v] + mu * R
            err = max(err, np.abs(R).max())
        W = W + mu * (Zc - J); err = max(err, np.abs(Zc - J).max())
        mu = min(rho * mu, mu_max)
        if err < tol:
            break
    return sum((z ** 2).sum(0) for z in Zr) + lam * sum((e ** 2).sum(0) for e in E)


def scone(X, psi=16, k=5, t=200, seed=0):
    rng = np.random.default_rng(seed); V, n = len(X), X[0].shape[0]
    psi = min(psi, n - 1); k = min(k, psi)
    cov = np.zeros(n)
    for _ in range(t):
        S = rng.choice(n, psi, replace=False)
        F = np.ones((n, psi), bool)
        for v in range(V):
            s = X[v][S]
            ds = np.sqrt(np.maximum(((s[:, None] - s[None]) ** 2).sum(-1), 0)); np.fill_diagonal(ds, np.inf)
            r = ds.min(1)
            d = np.sqrt(np.maximum((X[v] ** 2).sum(1)[:, None] - 2 * X[v] @ s.T + (s ** 2).sum(1)[None], 0))
            kth = np.partition(d, k - 1, 1)[:, k - 1:k]
            F &= (d <= kth) & (d <= r[None])
        cov += F.sum(1)
    return -cov / (psi * t)


def nc(X, k=10):
    V = len(X); N = [knn(x, k) for x in X]; n = X[0].shape[0]; s = np.zeros(n); c = 0
    for v in range(V):
        for w in range(v + 1, V):
            s += 1 - np.array([len(np.intersect1d(N[v][i], N[w][i], assume_unique=True)) for i in range(n)]) / k
            c += 1
    return s / c


def knn_dist(X, k=10):
    return np.mean([ranknorm(knn(x, k, return_dist=True)[1][:, -1]) for x in X], 0)


def iforest(X, seed=0):
    Z = np.hstack([x / np.sqrt(x.shape[1]) for x in X])
    return -IsolationForest(n_estimators=200, random_state=seed).fit(Z).score_samples(Z)


def nc_view(X, k=10):
    """(sample, view)-level neighbourhood consensus: 1 - mean_{w != h} |N_h(i) ∩ N_w(i)| / k."""
    V = len(X); N = [knn(x, k) for x in X]; n = X[0].shape[0]; s = np.zeros((n, V))
    for v in range(V):
        for w in range(v + 1, V):
            o = 1 - np.array([len(np.intersect1d(N[v][i], N[w][i], assume_unique=True)) for i in range(n)]) / k
            s[:, v] += o; s[:, w] += o
    return s / (V - 1)


def crosspred(X, k=10, M=None):
    """cross-view prediction residual per (sample, view): view h of sample i is predicted as the mean view-h of
    its k nearest neighbours found in the OTHER views (concatenated, each view scaled by 1/sqrt(d)); residual
    ||x_i^h - pred||^2 / d_h.  M (n x V bool) = observed mask (neighbours must observe h; only observed views used)."""
    V, n = len(X), X[0].shape[0]
    M = np.ones((n, V), bool) if M is None else np.asarray(M, bool)
    R = np.full((n, V), np.nan)
    for h in range(V):
        oth = [q for q in range(V) if q != h]
        Z = np.hstack([np.where(M[:, [q]], X[q], 0) / np.sqrt(X[q].shape[1]) for q in oth])
        cand = np.where(M[:, h])[0]
        sq = (Z ** 2).sum(1)
        for a in range(0, n, 1000):
            b = min(n, a + 1000)
            d = np.maximum(sq[a:b, None] - 2 * Z[a:b] @ Z[cand].T + sq[cand][None], 0)
            same = np.where(cand[None, :] == np.arange(a, b)[:, None]); d[same] = np.inf
            nn = cand[np.argpartition(d, k, 1)[:, :k]]
            pred = X[h][nn].mean(1)
            R[a:b, h] = ((X[h][a:b] - pred) ** 2).sum(1) / X[h].shape[1]
        R[~M[:, h], h] = np.nan
    return R


def iforest_view(X, seed=0):
    """per-view isolation forest score (n x V)."""
    return np.stack([-IsolationForest(n_estimators=200, random_state=seed).fit(x).score_samples(x) for x in X], 1)
