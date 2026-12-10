"""RDC-PFMVC (Reliability-guided Directed Collaborative Picture Fuzzy Multi-View Clustering)
and baselines, in plain NumPy.

Notation (per view h): X[h] (n, d_h), V[h] (K, d_h), feature weights theta[h] (d_h,),
picture-fuzzy triple (mu, eta, xi), effective membership ut = mu * (2 - xi) (rows sum to 1),
Membership step: data term sum_k a_ik u_ik^2 with a_ik = d_ik^(1/(m-1)) ("power-distance" form), so that with
lambda = 0 the step is exactly FCM with fuzzifier m, and with lambda > 0 the best response stays a closed-form
weighted projection onto the simplex. Prototypes use the FCM rule  v = sum u^m x / sum u^m.
"""
import numpy as np
from sklearn.cluster import KMeans

EPS = 1e-10


# ----------------------------------------------------------------------------- helpers
def concat_views(X):
    return np.hstack([x / np.sqrt(x.shape[1]) for x in X])


def kmeans_init(X, K, seed):
    km = KMeans(n_clusters=K, n_init=1, random_state=seed).fit(concat_views(X))
    return km.labels_


def soft_from_labels(lab, K, hard=0.9):
    U = np.full((len(lab), K), (1 - hard) / K)
    U[np.arange(len(lab)), lab] += hard
    return U / U.sum(1, keepdims=True)


def centers(x, U2):
    return (U2.T @ x) / (U2.sum(0)[:, None] + EPS)


def sqdist(x, V, theta=None):
    """weighted squared distance  d_ik = d_h * sum_j theta_j (x_ij - v_kj)^2  (theta uniform => Euclidean)."""
    if theta is None:
        return np.maximum(((x[:, None, :] - V[None]) ** 2).sum(-1), 0)
    w = theta * x.shape[1]
    xs, Vs = x * np.sqrt(w), V * np.sqrt(w)
    return np.maximum((xs ** 2).sum(1)[:, None] - 2 * xs @ Vs.T + (Vs ** 2).sum(1)[None], 0)


def weighted_simplex_proj(A, C, iters=60):
    """Row-wise solve  min_u sum_k A_k (u_k - C_k)^2  s.t. u in simplex  (A > 0).
    KKT: u_k = max(0, C_k + nu / A_k), nu found by bisection (f(nu) monotone)."""
    lo = -(C * A).max(1) - 1.0
    hi = A.max(1) + 1.0
    for _ in range(iters):
        nu = 0.5 * (lo + hi)
        f = np.maximum(0, C + nu[:, None] / A).sum(1)
        big = f > 1
        hi = np.where(big, nu, hi)
        lo = np.where(big, lo, nu)
    nu = 0.5 * (lo + hi)
    U = np.maximum(0, C + nu[:, None] / A)
    return U / U.sum(1, keepdims=True)


def entropy_rows(U):
    return -(U * np.log(U + EPS)).sum(1)


# ----------------------------------------------------------------------------- baselines
def fcm_concat(X, K, lab0, m=1.2, T=100, tol=1e-6):
    x = concat_views(X)
    U = soft_from_labels(lab0, K)
    for _ in range(T):
        V = centers(x, U ** m)
        D = sqdist(x, V) + EPS
        D = D / D.min(1, keepdims=True)
        Un = D ** (-1 / (m - 1)); Un /= Un.sum(1, keepdims=True)
        if np.abs(Un - U).max() < tol:
            U = Un; break
        U = Un
    return U.argmax(1), dict(U=U)


def cofkm(X, K, lab0, eta=0.5, m=1.2, T=100, tol=1e-6):
    """CoFKM (Cleuziou et al. 2009), m = 2: distances blended across views."""
    H = len(X)
    U = [soft_from_labels(lab0, K) for _ in range(H)]
    for _ in range(T):
        V = [centers(X[h], U[h] ** m) for h in range(H)]
        D = [sqdist(X[h], V[h]) for h in range(H)]
        Dm = sum(D) / H
        Un = []
        for h in range(H):
            Dt = (1 - eta) * D[h] + eta * Dm + EPS
            Dt = Dt / Dt.min(1, keepdims=True)
            u = Dt ** (-1 / (m - 1)); Un.append(u / u.sum(1, keepdims=True))
        ch = max(np.abs(Un[h] - U[h]).max() for h in range(H))
        U = Un
        if ch < tol:
            break
    Ustar = sum(U) / H
    return Ustar.argmax(1), dict(U=Ustar)


# ----------------------------------------------------------------------------- RDC-PFMVC
def rdc_pfmvc(X, K, lab0, *, m=1.2, lam_max=1.0, rho=10.0, zeta=10.0, kappa=1.0,
              gamma_theta=1.0, gamma_w=1.0, alpha=0.6,
              picture=True, reliability=True, adaptive_lam=True, collaborate=True,
              feature_weight=True, delta=None, T=60, T_in=50, tol=1e-5, anneal=10,
              rel_mode="agree", consensus="distance", return_trace=False):
    """RDC-PFMVC. Switches give the ablations:
       collaborate=False -> independent FC-PFS per view + reliability-weighted consensus
       reliability=False -> beta uniform (rho = 0)
       adaptive_lam=False -> lambda_i^h = lam_max/2 * a_min (constant strength)
       picture=False     -> xi = eta = 0 (plain fuzzy; reliability uses entropy only)
       delta (n,H) 0/1   -> missing-view indicator (complete if None)
       rel_mode: "entropy" -> r = 1 - mean(xi) - kappa*H(u)/log K            (original proposal)
                 "agree"   -> r = (1 - E_h) + g_ih - mean(xi) - kappa*H(u)/log K, where
                              E_h = within/total dispersion of view h (view quality) and
                              g_ih = 1 - 0.5*||u_i^h - mean_{l!=h} u_i^l||_1 (sample-level cross-view agreement)
       consensus: "membership" -> reliability-weighted average of view memberships
                  "distance"   -> u*_ik ∝ (sum_h c_ih * dhat_ik^h)^(-1/(m-1)), dhat = per-sample normalised distance
    """
    H, n = len(X), X[0].shape[0]
    delta = np.ones((n, H)) if delta is None else delta.astype(float)
    U0 = soft_from_labels(lab0, K)
    ut = [U0.copy() for _ in range(H)]
    xi = [np.zeros((n, K)) for _ in range(H)]
    eta = [np.full((n, K), 1.0 / K) if picture else np.zeros((n, K)) for _ in range(H)]
    theta = [np.ones(x.shape[1]) / x.shape[1] for x in X]
    w = np.ones(H) / H
    q = 1.0 / (m - 1)
    V = [centers(X[h], (delta[:, h:h + 1] * ut[h]) ** m) for h in range(H)]
    trace = dict(inner_iters=[], change=[], beta=None)
    logK = np.log(K)
    E = np.full(H, 0.5)

    def compute_rel():
        base = np.stack([1 - xi[h].mean(1) - kappa * entropy_rows(ut[h]) / logK for h in range(H)], 1)
        if rel_mode == "agree":
            g = np.zeros((n, H))
            for h in range(H):
                others = [l for l in range(H) if l != h]
                cnt = delta[:, others].sum(1, keepdims=True)
                ubar = sum(delta[:, l:l + 1] * ut[l] for l in others) / np.maximum(cnt, 1)
                g[:, h] = np.where(cnt[:, 0] > 0, 1 - 0.5 * np.abs(ut[h] - ubar).sum(1), 1.0)
            base = base + g + (1 - E)[None]
        return delta * base

    for t in range(T):
        rho_t = rho * min(1.0, (t + 1) / anneal) if reliability else 0.0
        D = [sqdist(X[h], V[h], theta[h] if feature_weight else None) for h in range(H)]
        # a_ik = (d_ik / min_k d_ik)^q : per-sample rescaling leaves the best response unchanged because
        # lambda_i^h is proportional to min_k a_ik (scale-invariant game); 0 if the view is missing.
        A = [np.minimum((D[h] + EPS) / (D[h].min(1, keepdims=True) + EPS), 1e6) ** q * delta[:, h:h + 1]
             for h in range(H)]
        # ---- reliability r_i^h, directed weights beta_i^{h<-l}, adaptive strengths lambda_i^h
        r = compute_rel()                                                        # (n,H)
        logits = rho_t * r + np.log(delta + EPS)                                 # missing views never teach
        B = np.zeros((n, H, H))                                                  # B[i,h,l] = beta_i^{h<-l}
        for h in range(H):
            lg = logits.copy(); lg[:, h] = -np.inf
            lg -= lg.max(1, keepdims=True)
            e = np.exp(lg); B[:, h, :] = e / (e.sum(1, keepdims=True) + EPS)
        teach = (B * r[:, None, :]).sum(2)                                       # (n,H) reliability of teachers
        amin = [np.where(delta[:, h] > 0, A[h].min(1), 1.0) + 1e-6 for h in range(H)]
        if not collaborate:
            lam = [np.zeros(n) for _ in range(H)]
        elif adaptive_lam:
            lam = [lam_max * amin[h] / (1 + np.exp(-zeta * (teach[:, h] - r[:, h]))) for h in range(H)]
        else:
            lam = [0.5 * lam_max * amin[h] for h in range(H)]
        # ---- inner loop: Jacobi best-response iterations to the Nash equilibrium
        old = [u.copy() for u in ut]
        for it in range(T_in):
            prev = [u.copy() for u in ut]
            Tgt = [sum(B[:, h, l:l + 1] * prev[l] for l in range(H) if l != h) for h in range(H)]
            for h in range(H):
                Ah = A[h] + lam[h][:, None] + 1e-12
                Ch = lam[h][:, None] * Tgt[h] / Ah
                # missing view & lambda>0: projection returns the target itself
                ut[h] = weighted_simplex_proj(Ah, Ch)
            ch_in = max(np.abs(ut[h] - prev[h]).max() for h in range(H))
            if ch_in < 1e-7 or not collaborate:
                break
        trace["inner_iters"].append(it + 1)
        # ---- picture-fuzzy components (FC-PFS updates)
        for h in range(H):
            if picture:
                mu = ut[h] / (2 - xi[h])
                s = np.clip(mu + eta[h], 0, 1)
                xi[h] = np.clip(1 - s - (1 - s ** alpha) ** (1 / alpha), 0, 1)
                e = np.exp(-xi[h])
                eta[h] = e / e.sum(1, keepdims=True) * (1 - xi[h].mean(1, keepdims=True))
        # ---- prototypes, feature weights, view weights
        for h in range(H):
            W2 = (delta[:, h:h + 1] * ut[h]) ** m
            V[h] = centers(X[h], W2)
            if feature_weight:
                Dj = (W2[:, :, None] * (X[h][:, None, :] - V[h][None]) ** 2).sum((0, 1))
                # within-cluster dispersion relative to the feature's total dispersion (scale-free),
                # otherwise low-variance (noise) PCA components would receive the largest weights
                Tj = W2.sum(1) @ (X[h] - X[h].mean(0)) ** 2
                Rj = Dj / (Tj + EPS)
                z = -Rj / (gamma_theta * Rj.mean() + EPS)
                z -= z.max(); theta[h] = np.exp(z) / np.exp(z).sum()
        Dn = [sqdist(X[h], V[h], theta[h] if feature_weight else None) for h in range(H)]
        # view cost = within-cluster dispersion / total dispersion (scale- and dimension-free)
        E = np.array([((delta[:, h:h + 1] * ut[h]) ** m * Dn[h]).sum() /
                      (((delta[:, h:h + 1] * ut[h]) ** m).sum(1) @ sqdist(X[h], X[h].mean(0, keepdims=True),
                       theta[h] if feature_weight else None)[:, 0] + EPS)
                      for h in range(H)])
        z = -E / (gamma_w * E.mean() + EPS); z -= z.max(); w = np.exp(z) / np.exp(z).sum()
        change = max(np.abs(ut[h] - old[h]).max() for h in range(H))
        trace["change"].append(change)
        if change < tol and t >= anneal:
            break

    r = compute_rel()
    # consensus weights: softmax over views of rho * r (sample level) times global view weights w
    lg = rho * r + np.log(delta + EPS) + np.log(w + EPS)[None]
    lg -= lg.max(1, keepdims=True); cw = np.exp(lg); cw /= cw.sum(1, keepdims=True)
    if consensus == "membership":
        Ustar = sum(cw[:, h:h + 1] * ut[h] for h in range(H))
    else:
        Dn = [sqdist(X[h], V[h], theta[h] if feature_weight else None) for h in range(H)]
        Dhat = sum(cw[:, h:h + 1] * (Dn[h] + EPS) / (Dn[h].mean(1, keepdims=True) + EPS) * delta[:, h:h + 1]
                   for h in range(H))
        Ustar = (Dhat / Dhat.min(1, keepdims=True)) ** (-q)
        Ustar /= Ustar.sum(1, keepdims=True)
    conflict = sum((B[:, h, l] * ((ut[h] - ut[l]) ** 2).sum(1)) for h in range(H) for l in range(H) if l != h)
    trace["beta"] = B.mean(0)
    info = dict(U=Ustar, Uviews=ut, r=r, cw=cw, w=w, conflict=conflict, xi=xi, outer_iters=t + 1, trace=trace)
    return Ustar.argmax(1), info


# ============================================================================= RDC-PFMVC v2
def _own_response(A):
    """data-only best response (lambda = 0): FCM step u_k ∝ 1/a_k."""
    U = 1.0 / A
    return U / U.sum(1, keepdims=True)


def rdc_pfmvc_v2(X, K, lab0, *, m=1.2, lam_max=5.0, rho=10.0, zeta=10.0, omega=0.5, xi_max=0.5,
                 gamma_theta=1.0, gamma_w=1.0, picture=True, reliability=True, adaptive_lam=True,
                 collaborate=True, feature_weight=True, consensus="hybrid", delta=None, view_quality=True,
                 coupling="membership", kappa_max=0.5,
                 T=40, T_in=30, tol=1e-5, anneal=5):
    """RDC-PFMVC v2.
    Changes w.r.t. v1:
      (1) refusal xi_ik^h = xi_max * s_i^h * (1 - u_ik^h), with sample-level uncertainty score
          s_i^h = omega * ambiguity_i^h + (1 - omega) * conflict_i^h, where
          ambiguity = 1 - (top1 - top2) of the view's OWN response and
          conflict  = 0.5 * || own_u_i^h - weighted mean of the other views' own responses ||_1;
      (2) reliability r_i^h = (1 - E_h) + (1 - s_i^h) is computed from the views' OWN (pre-collaboration)
          responses, so the collaboration cannot erase the signal; picture=False -> s from ambiguity only and
          xi = eta = 0 (plain fuzzy ablation);
      (3) consensus: "membership" (late fusion), "distance" (reliability-weighted early fusion of globally
          normalised distances) or "hybrid" (normalised geometric mean of the two);
      (4) lam_max chosen without labels by select_lambda() (see below).
    coupling="distance": knowledge is exchanged as (globally normalised) distance profiles instead of
      memberships:  dtilde_i^h = (1 - k_i^h) dhat_i^h + k_i^h * sum_l beta_i^{h<-l} dhat_i^l,
      k_i^h = kappa_max * sigmoid(zeta (teach - r)) (missing view: k = 1), then u^h ∝ dtilde^(-1/(m-1)).
      Mixing BEFORE the power transform avoids the max-like behaviour of summing per-view powered distances.
    """
    H, n = len(X), X[0].shape[0]
    delta = np.ones((n, H)) if delta is None else delta.astype(float)
    q = 1.0 / (m - 1)
    U0 = soft_from_labels(lab0, K)
    ut = [U0.copy() for _ in range(H)]
    theta = [np.ones(x.shape[1]) / x.shape[1] for x in X]
    w = np.ones(H) / H
    E = np.full(H, 0.5)
    V = [centers(X[h], (delta[:, h:h + 1] * ut[h]) ** m) for h in range(H)]
    trace = dict(inner_iters=[], change=[])

    def own_and_scores(D):
        A = [np.minimum((D[h] + EPS) / (D[h].min(1, keepdims=True) + EPS), 1e6) ** q for h in range(H)]
        own = [_own_response(A[h]) for h in range(H)]
        amb = np.zeros((n, H)); conf = np.zeros((n, H))
        for h in range(H):
            srt = np.sort(own[h], 1)
            amb[:, h] = 1 - (srt[:, -1] - srt[:, -2])
            others = [l for l in range(H) if l != h]
            wt = np.stack([w[l] * delta[:, l] for l in others], 1)
            ubar = sum(wt[:, j:j + 1] * own[l] for j, l in enumerate(others)) / (wt.sum(1, keepdims=True) + EPS)
            conf[:, h] = np.where(wt.sum(1) > 0, 0.5 * np.abs(own[h] - ubar).sum(1), 0.0)
        s = omega * amb + (1 - omega) * conf if picture else amb
        r = delta * (((1 - E)[None] if view_quality else 0.0) + 1 - s)
        return A, own, s, r

    for t in range(T):
        rho_t = rho * min(1.0, (t + 1) / anneal) if reliability else 0.0
        D = [sqdist(X[h], V[h], theta[h] if feature_weight else None) for h in range(H)]
        A, own, s, r = own_and_scores(D)
        A = [A[h] * delta[:, h:h + 1] for h in range(H)]
        logits = rho_t * r + np.log(delta + EPS)
        B = np.zeros((n, H, H))
        for h in range(H):
            lg = logits.copy(); lg[:, h] = -np.inf
            lg -= lg.max(1, keepdims=True)
            e = np.exp(lg) * delta                       # only OBSERVED views can teach
            e[:, h] = 0
            B[:, h, :] = e / np.maximum(e.sum(1, keepdims=True), EPS)
        has_teacher = B.sum(2) > 0.5                     # (n,H); False if no other view observed
        teach = (B * r[:, None, :]).sum(2)
        amin = [np.where(delta[:, h] > 0, A[h].min(1), 1.0) + 1e-6 for h in range(H)]
        if not collaborate:
            lam = [np.zeros(n) for _ in range(H)]
        elif adaptive_lam:
            lam = [lam_max * amin[h] / (1 + np.exp(-zeta * (teach[:, h] - r[:, h]))) for h in range(H)]
        else:
            lam = [0.5 * lam_max * amin[h] for h in range(H)]
        lam = [lam[h] * has_teacher[:, h] for h in range(H)]
        old = [u.copy() for u in ut]
        if coupling == "distance":
            Dh = [D[h] / (D[h][delta[:, h] > 0].mean() + EPS) for h in range(H)]
            for h in range(H):
                sig = 1 / (1 + np.exp(-zeta * (teach[:, h] - r[:, h])))
                kap = np.where(delta[:, h] > 0, (kappa_max * sig if adaptive_lam else 0.5 * kappa_max)
                               if collaborate else 0.0, 1.0) * has_teacher[:, h]
                kap = kap[:, None]
                mix = sum(B[:, h, l:l + 1] * Dh[l] * delta[:, l:l + 1] for l in range(H) if l != h)
                Dt = (1 - kap) * np.where(delta[:, h:h + 1] > 0, Dh[h], 0) + kap * mix + EPS
                ut[h] = _own_response((Dt / Dt.min(1, keepdims=True)) ** q)
            T_in_eff = 0
        else:
            T_in_eff = T_in
        for it in range(T_in_eff):
            prev = [u.copy() for u in ut]
            Tgt = [sum(B[:, h, l:l + 1] * prev[l] for l in range(H) if l != h) for h in range(H)]
            for h in range(H):
                Ah = A[h] + lam[h][:, None] + 1e-12
                ut[h] = weighted_simplex_proj(Ah, lam[h][:, None] * Tgt[h] / Ah, iters=45)
            if max(np.abs(ut[h] - prev[h]).max() for h in range(H)) < 1e-6 or not collaborate:
                break
        trace["inner_iters"].append(it + 1 if T_in_eff else 0)
        for h in range(H):
            W2 = (delta[:, h:h + 1] * ut[h]) ** m
            V[h] = centers(X[h], W2)
            if feature_weight:
                Dj = (W2[:, :, None] * (X[h][:, None, :] - V[h][None]) ** 2).sum((0, 1))
                Tj = W2.sum(1) @ (X[h] - X[h].mean(0)) ** 2
                Rj = Dj / (Tj + EPS)
                z = -Rj / (gamma_theta * Rj.mean() + EPS); z -= z.max()
                theta[h] = np.exp(z) / np.exp(z).sum()
        Dn = [sqdist(X[h], V[h], theta[h] if feature_weight else None) for h in range(H)]
        # view quality measured with UNWEIGHTED distances: with theta, a view can make itself look compact
        # by concentrating theta on a few features (self-reinforcing, observed on MSRC-v5)
        Du = [sqdist(X[h], V[h]) for h in range(H)]
        E = np.array([((delta[:, h:h + 1] * ut[h]) ** m * Du[h]).sum() /
                      (((delta[:, h:h + 1] * ut[h]) ** m).sum(1) @ sqdist(X[h], X[h].mean(0, keepdims=True))[:, 0]
                       + EPS) for h in range(H)])
        E = np.clip(E, 0, 1)
        z = -E / (gamma_w * E.mean() + EPS); z -= z.max(); w = np.exp(z) / np.exp(z).sum()
        change = max(np.abs(ut[h] - old[h]).max() for h in range(H))
        trace["change"].append(change)
        if change < tol and t >= anneal:
            break

    # ---- final picture-fuzzy layer and consensus
    D = [sqdist(X[h], V[h], theta[h] if feature_weight else None) for h in range(H)]
    _, own, s, r = own_and_scores(D)
    if picture:
        xi = [xi_max * s[:, h:h + 1] * (1 - ut[h]) for h in range(H)]
        mu = [ut[h] / (2 - xi[h]) for h in range(H)]
        eta = []
        for h in range(H):
            e = np.exp(-xi[h]); et = e / e.sum(1, keepdims=True) * (1 - xi[h].mean(1, keepdims=True))
            eta.append(np.minimum(et, np.maximum(1 - mu[h] - xi[h], 0)))
    else:
        xi = [np.zeros((n, K))] * H; mu = ut; eta = [np.zeros((n, K))] * H
    lg = rho * r + np.log(delta + EPS) + np.log(w + EPS)[None]
    lg -= lg.max(1, keepdims=True); cw = np.exp(lg); cw /= cw.sum(1, keepdims=True)
    Um = sum(cw[:, h:h + 1] * ut[h] for h in range(H))
    Dstar = sum(cw[:, h:h + 1] * delta[:, h:h + 1] * D[h] / (D[h][delta[:, h] > 0].mean() + EPS) for h in range(H))
    Ud = (Dstar / (Dstar.min(1, keepdims=True) + EPS) + EPS) ** (-q); Ud /= Ud.sum(1, keepdims=True)
    if consensus == "membership":
        Ustar = Um
    elif consensus == "distance":
        Ustar = Ud
    else:
        Ustar = np.sqrt(Um * Ud); Ustar /= Ustar.sum(1, keepdims=True)
    conflict = sum((B[:, h, l] * ((ut[h] - ut[l]) ** 2).sum(1)) for h in range(H) for l in range(H) if l != h)
    info = dict(U=Ustar, Uviews=ut, r=r, s=s, w=w, cw=cw, xi=xi, mu=mu, eta=eta, conflict=conflict,
                outer_iters=t + 1, trace=trace)
    return Ustar.argmax(1), info


def select_lambda(X, K, lab0, grid=(1.0, 5.0, 20.0), **kw):
    """Label-free choice of lam_max: maximise the silhouette of the consensus partition computed on the
    reliability-weighted fused distance space (concatenated, view-normalised features)."""
    from sklearn.metrics import silhouette_score
    Z = concat_views(X)
    best = None
    for lam in grid:
        p, info = rdc_pfmvc_v2(X, K, lab0, lam_max=lam, **kw)
        sc = silhouette_score(Z, p) if len(np.unique(p)) > 1 else -1
        if best is None or sc > best[0]:
            best = (sc, lam, p, info)
    best[3]["lam_selected"] = best[1]
    return best[2], best[3]
