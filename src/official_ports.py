"""Line-by-line Python ports of the authors' official MATLAB code (scores only; AUROC computed by the caller).

LDSR   Li, Li, Ding, Zhang, Fu, AAAI 2018.  github.com/kailigo/mvod  LDSR.m
       (column normalisation; inexact ALM with iteratively re-weighted l2,1 for Ze; outlier score
        err1 + lambda1 * err2 = -consistency, incl. the reset of err2 exactly as in LDSR.m)
SRLSP  Wang, Chen, Lai, Fu, Zhou, Zheng, ACM TKDD 2023.  github.com/wy54224/SRLSP  SRLSP.m
"""
import numpy as np
from mvod_baselines import knn


def ldsr_official(X, lambda1=0.01, alpha=1.0, beta=1.0, max_iter=1000, tol=1e-6, return_parts=False, per_view=False):
    Xs = [np.array(x.T, dtype=np.float64) for x in X]          # d x n as in LDSR.m
    nv, ns = len(Xs), Xs[0].shape[1]
    max_mu, mu, rho, epi = 1e10, 1e-4, 1.3, 1e-3
    for v in range(nv):
        nr = np.linalg.norm(Xs[v], axis=0); ok = nr >= 1e-8
        Xs[v][:, ok] /= nr[ok]
    XtX = [x.T @ x for x in Xs]; sumXtX = sum(XtX)
    Ze = [np.zeros((ns, ns)) for _ in range(nv)]; E = [np.zeros_like(x) for x in Xs]; Q = [np.zeros_like(x) for x in Xs]
    P = np.zeros((ns, ns)); Zc = np.zeros((ns, ns)); I = np.eye(ns)
    for it in range(max_iter):
        U, s, Vt = np.linalg.svd(Zc + P / mu, full_matrices=False)
        svp = int((s > 1 / mu).sum())
        J = (U[:, :svp] * (s[:svp] - 1 / mu)) @ Vt[:svp] if svp >= 1 else np.zeros_like(Zc)
        t1 = sum(XtX[i] @ Ze[i] for i in range(nv)); t2 = sum(Xs[i].T @ E[i] for i in range(nv))
        t3 = sum(Xs[i].T @ Q[i] for i in range(nv))
        Zc = np.linalg.solve(mu * I + mu * sumXtX, -P + mu * J + mu * sumXtX - mu * t1 - mu * t2 + t3)
        brk = False
        for i in range(nv):
            r = 0.5 / np.sqrt((Ze[i] ** 2).sum(1) + epi)
            A1 = mu * Xs[i].T @ (Xs[i] @ Zc + E[i] - Xs[i] - Q[i] / mu)
            Ze[i] = -np.linalg.solve(2 * alpha * np.diag(r) + mu * XtX[i], A1)
            T1 = Xs[i] - Xs[i] @ Zc - Xs[i] @ Ze[i]; T2 = T1 + Q[i] / mu
            nw = np.linalg.norm(T2, axis=0)
            E[i] = T2 * np.where(nw > beta / mu, (nw - beta / mu) / np.maximum(nw, 1e-300), 0.0)
            leq1 = T1 - E[i]; Q[i] = Q[i] + leq1 * mu
            if np.abs(leq1).max() < tol:
                brk = True; break
        leq2 = Zc - J; P = P + leq2 * mu
        if brk and np.abs(leq2).max() < tol:
            break
        mu = min(max_mu, mu * rho)
    if per_view:   # localisation: per-view terms ||Ze^v_i|| + lambda1 ||E^v_i|| (no cross-view reset)
        return np.stack([np.linalg.norm(Ze[j], axis=0) + lambda1 * np.linalg.norm(E[j], axis=0) for j in range(nv)], 1)
    score = np.zeros(ns); e1 = np.zeros(ns); e2 = np.zeros(ns)
    for i in range(ns):
        err1 = 0.0; err2 = 0.0
        for j in range(nv):
            err1 += np.linalg.norm(Ze[j][:, i])
            if np.any(E[j][:, i]):
                err2 += np.linalg.norm(E[j][:, i])
            else:
                err2 = 0.0
        score[i] = err1 + lambda1 * err2            # = -consistency
        e1[i], e2[i] = err1, err2
    return (e1, e2) if return_parts else score


def _srlsp_solve(d, g):
    sd = np.sort(d); N = len(d); acc = 0.0; lam = 0.0
    for p in range(N):
        acc += sd[p]; lam = (2 * g + acc) / (p + 1)
        if lam > sd[p] and (p == N - 1 or lam <= sd[p + 1]):
            break
    return np.maximum(0, lam - d) / (2 * g)


def srlsp_official(X, k=7, lam=0.1, mu=1.0, gamma=0.1, max_iter=1000, stop=1e-2, per_view=False):
    V, N = len(X), X[0].shape[0]
    nb = [set() for _ in range(N)]
    for v in range(V):
        nv = np.hstack([np.arange(N)[:, None], knn(X[v], k)])       # knnsearch(X,X,k+1) incl. self
        for i in range(N):
            nb[i].update(nv[i].tolist())
    nb = [np.array(sorted(s - {i})) for i, s in enumerate(nb)]
    XN = [[X[v][nb[i]] for v in range(V)] for i in range(N)]
    XXT = [[XN[i][v] @ XN[i][v].T for v in range(V)] for i in range(N)]
    XiXT = [[X[v][i] @ XN[i][v].T for v in range(V)] for i in range(N)]
    Dv = [[np.sqrt(((X[v][i][None] - XN[i][v]) ** 2).sum(1)) for v in range(V)] for i in range(N)]
    Z = [np.zeros(len(nb[i])) for i in range(N)]
    Zv = [[np.eye(1, len(nb[i]))[0] for _ in range(V)] for i in range(N)]

    def obj():
        val = 0.0
        for i in range(N):
            for v in range(V):
                val += ((X[v][i] - Z[i] @ XN[i][v]) ** 2).sum() + lam * ((Z[i] - Zv[i][v]) ** 2).sum() + mu * (Dv[i][v] * Zv[i][v]).sum()
            val += gamma * (Z[i] ** 2).sum()
        return val
    prev = obj()
    for it in range(max_iter):
        for i in range(N):
            for v in range(V):
                Zv[i][v] = _srlsp_solve(Dv[i][v] - 2 * lam / mu * Z[i], lam / mu)
            A = (lam * V + gamma) * np.eye(len(nb[i])); b = np.zeros(len(nb[i]))
            for v in range(V):
                A += XXT[i][v]; b += XiXT[i][v] + lam * Zv[i][v]
            Z[i] = np.linalg.solve(A.T, b)                            # Z_i = b / A  (row vector)
        val = obj()
        if prev - val < stop:
            break
        prev = val
    sc = np.zeros((N, V))
    for i in range(N):
        for v in range(V):
            sc[i, v] = ((X[v][i] - Z[i] @ XN[i][v]) ** 2).sum() + lam * ((Z[i] - Zv[i][v]) ** 2).sum()
    return sc if per_view else sc.sum(1)      # per-view terms of the SRLSP score (used for localisation, E4)
