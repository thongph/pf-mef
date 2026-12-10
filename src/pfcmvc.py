"""PF-CoMVC (v3): Picture-Fuzzy Collaborative Multi-View Clustering with observed-only distance coupling.

Objective (H views, n samples, K clusters, delta_ih = 1 if view h of sample i is observed):

    J(U, V, Theta) = sum_h sum_i sum_k (u_ik^h)^m * Dt_ik^h  +  sum_h gamma_h * sum_j theta_hj log(theta_hj / p_hj)

    D_ik^h  = sum_j theta_hj (x_ij^h - v_kj^h)^2 / s2_hj   (theta in simplex; s2_hj = variance of feature j)
    regulariser: gamma_h * KL(theta_h || p_h), p_hj = s2_hj / sum_j s2_hj, so that theta = p gives the plain
    Euclidean distance divided by the view's total variance (comparable across views). Standardising features
    without this prior would let low-variance (noise) PCA components dominate the distance.
    Dt_ik^h = (1 - kap_i^h) * delta_ih * D_ik^h + kap_i^h * sum_{l != h} pi_i^{hl} D_ik^l
    pi_i^{hl} = delta_il / sum_{l' != h} delta_il'                (ONLY OBSERVED views teach)
    kap_i^h  = kappa if view h observed and another view observed; 0 if no other view observed; 1 if h missing.

Alternating optimisation, every block solved exactly (=> J non-increasing, Theorem 1):
    u_i^h   = FCM rule on Dt_i^h                       (simplex, closed form)
    v_k^h   = sum_i W_ik^h x_i^h / sum_i W_ik^h,  W_ik^h = (1-kap_i^h) delta_ih (u_ik^h)^m
                                                          + sum_{g != h} kap_i^g pi_i^{gh} (u_ik^g)^m
    theta_hj ∝ p_hj exp(-G_hj / gamma_h),  G_hj = sum_{i,k} W_ik^h (x_ij - v_kj)^2 / s2_hj
    (gamma_h is fixed once after the first iteration, so it is a constant of J.)

Picture-fuzzy layer (computed from each view's OWN response, i.e. before collaboration):
    own_i^h = FCM rule on D_i^h ; ambiguity a = 1 - (top1 - top2) ; conflict c = 0.5 ||own_i^h - mean_{l obs, l!=h} own_i^l||_1
    s_i^h = omega a + (1 - omega) c ;  xi_ik^h = xi_max s_i^h (1 - u_ik^h) ; mu = u / (2 - xi) ; eta = FC-PFS rule (clipped)
Consensus (reliability-weighted early fusion):
    c_ih ∝ delta_ih exp(-rho s_i^h) ;  D*_i = sum_h c_ih D_i^h ;  u*_i = FCM rule on D*_i
Uncertainty of a sample for selective clustering: sum_h c_ih s_i^h.
"""
import numpy as np

EPS = 1e-12


def fuzzifier_sj(n, d):
    """Schwaemmle & Jensen (Bioinformatics 2010) data-driven fuzzifier as a function of n and d."""
    return 1 + (1418 / n + 22.05) * d ** -2 + (12.33 / n + 0.243) * d ** (-0.0406 * np.log(n) - 0.1134)


def fcm_rule(D, m):
    R = (D + EPS) / (D.min(1, keepdims=True) + EPS)
    U = np.minimum(R, 1e8) ** (-1.0 / (m - 1))
    return U / U.sum(1, keepdims=True)


def soft_from_labels(lab, K, hard=0.9):
    U = np.full((len(lab), K), (1 - hard) / K)
    U[np.arange(len(lab)), lab] += hard
    return U / U.sum(1, keepdims=True)


def _sqd(x, V, w):
    """sum_j w_j (x_ij - v_kj)^2 for all i, k."""
    xs, Vs = x * np.sqrt(w), V * np.sqrt(w)
    return np.maximum((xs ** 2).sum(1)[:, None] - 2 * xs @ Vs.T + (Vs ** 2).sum(1)[None], 0)


def pfcmvc(X, K, lab0, *, m=None, kappa=0.5, rho=10.0, omega=0.5, xi_max=0.5, gamma=1.0,
           feature_weight=True, collaborate=True, delta=None, T=100, tol=1e-6,
           gate=None, gate_p=2.0, outer=5, kappa_max=0.95, warm=True):
    """gate (reliability-gated collaboration, updated between outer rounds; J is minimised exactly with the
    gates FIXED inside each round, so J is monotone within every round):
         g_il = delta_il * (1 - s_il)^gate_p          (s from the picture-fuzzy layer of the previous round)
         "teacher":  pi_i^{hl} ∝ g_il                 (unreliable views teach less), kappa unchanged
         "relative": pi as "teacher" and kappa_i^h = min(kappa_max, 2 kappa T_ih / (T_ih + g_ih)),
                     T_ih = sum_l pi_i^{hl} g_il      (learn more when the teachers are more reliable than you)
    warm=True: round 0 runs WITHOUT collaboration between observed views (missing views still learn), so the
         first gates are computed before any corruption can propagate.
    """
    H, n = len(X), X[0].shape[0]
    delta = np.ones((n, H)) if delta is None else np.asarray(delta, float)
    if m is None:
        m = float(fuzzifier_sj(n, np.mean([x.shape[1] for x in X])))
    obs = [delta[:, h] > 0 for h in range(H)]
    s2 = [np.maximum(X[h][obs[h]].var(0), 1e-8) for h in range(H)]
    prior = [v / v.sum() for v in s2]
    theta = [p.copy() for p in prior]
    gam = [None] * H

    # coupling coefficients (fixed by the missing pattern)
    nobs = delta.sum(1, keepdims=True)
    others = nobs - delta                                            # number of OTHER observed views
    Pi = np.zeros((n, H, H))                                         # Pi[i,h,l] = pi_i^{hl}
    for h in range(H):
        for l in range(H):
            if l != h:
                Pi[:, h, l] = delta[:, l] / np.maximum(others[:, h], 1)
    kap = np.where(delta > 0, np.where(others > 0, kappa if collaborate else 0.0, 0.0), 1.0)   # (n,H)

    kap0 = kap.copy()
    U = [soft_from_labels(lab0, K) for _ in range(H)]
    J_hist = []
    J_segments = []

    def view_dist(V):
        return [_sqd(X[h], V[h], theta[h] / s2[h]) for h in range(H)]

    def weights(U):
        Um = [u ** m for u in U]
        W = []
        for h in range(H):
            w = (1 - kap[:, h:h + 1]) * delta[:, h:h + 1] * Um[h]
            for g in range(H):
                if g != h:
                    w = w + kap[:, g:g + 1] * Pi[:, g, h:h + 1] * Um[g]
            W.append(w)
        return W

    def coupled(D):
        Dt = []
        for h in range(H):
            mix = sum(Pi[:, h, l:l + 1] * D[l] for l in range(H) if l != h)
            Dt.append((1 - kap[:, h:h + 1]) * delta[:, h:h + 1] * D[h] + kap[:, h:h + 1] * mix)
        return Dt

    def objective(U, D):
        Dt = coupled(D)
        J = sum(((U[h] ** m) * Dt[h]).sum() for h in range(H))
        if feature_weight and gam[0] is not None:
            J += sum(gam[h] * (theta[h] * np.log((theta[h] + EPS) / prior[h])).sum() for h in range(H))
        return J

    def scores(V):
        D = view_dist(V)
        own = [fcm_rule(D[h], m) for h in range(H)]
        s = np.zeros((n, H))
        for h in range(H):
            srt = np.sort(own[h], 1)
            amb = 1 - (srt[:, -1] - srt[:, -2])
            oth = [l for l in range(H) if l != h]
            cnt = sum(delta[:, l:l + 1] for l in oth)
            ubar = sum(delta[:, l:l + 1] * own[l] for l in oth) / np.maximum(cnt, 1)
            conf = np.where(cnt[:, 0] > 0, 0.5 * np.abs(own[h] - ubar).sum(1), 0.0)
            s[:, h] = omega * amb + (1 - omega) * conf
        return D, s * delta

    V = None
    t_total = 0
    rounds = outer if (gate and collaborate) else 1
    if gate and collaborate and warm:
        kap[:] = np.where(delta > 0, 0.0, kap0)
    for rnd in range(rounds):
      J_hist = []
      for t in range(T):
          # ---- prototypes (exact minimiser given U, Theta)
          W = weights(U)
          V = [(W[h].T @ X[h]) / (W[h].sum(0)[:, None] + EPS) for h in range(H)]
          # ---- feature weights (exact minimiser of the entropy-regularised problem)
          if feature_weight:
              for h in range(H):
                  G = np.einsum("ik,ikj->j", W[h], (X[h][:, None, :] - V[h][None]) ** 2) / s2[h]
                  if gam[h] is None:
                      gam[h] = gamma * G.mean() + EPS          # fixed once -> constant of J
                  z = np.log(prior[h]) - G / gam[h]; z -= z.max()
                  theta[h] = np.exp(z) / np.exp(z).sum()
          # ---- memberships (exact minimiser)
          D = view_dist(V)
          Dt = coupled(D)
          Un = [fcm_rule(Dt[h], m) for h in range(H)]
          ch = max(np.abs(Un[h] - U[h]).max() for h in range(H))
          U = Un
          J_hist.append(objective(U, D))
          if ch < tol:
              break

      t_total += t + 1
      J_segments.append(np.array(J_hist))
      if rnd == rounds - 1:
          break
      # ---- update the reliability gates for the next round (fixed during that round)
      _, s_g = scores(V)
      if gate == "uniform":                     # ablation: warm start + rounds, but NO gating
          kap[:] = kap0
          continue
      g = delta * (1 - np.clip(s_g, 0, 1)) ** gate_p + 1e-6 * delta
      for h in range(H):
          tot = sum(g[:, l] for l in range(H) if l != h)
          for l in range(H):
              if l != h:
                  Pi[:, h, l] = np.where(tot > 0, g[:, l] / np.maximum(tot, 1e-12), 0.0)
      if gate != "relative":
          kap[:] = kap0
      else:
          for h in range(H):
              Th = sum(Pi[:, h, l] * g[:, l] for l in range(H) if l != h)
              kr = np.minimum(kappa_max, 2 * kappa * Th / (Th + g[:, h] + 1e-12))
              kap[:, h] = np.where((delta[:, h] > 0) & (kap0[:, h] > 0), kr, kap0[:, h])

    # ---- picture-fuzzy layer from each view's OWN response
    D, s = scores(V)
    own = None
    xi = [xi_max * s[:, h:h + 1] * (1 - U[h]) for h in range(H)]
    mu = [U[h] / (2 - xi[h]) for h in range(H)]
    eta = []
    for h in range(H):
        e = np.exp(-xi[h]); et = e / e.sum(1, keepdims=True) * (1 - xi[h].mean(1, keepdims=True))
        eta.append(np.minimum(et, np.maximum(1 - mu[h] - xi[h], 0)))
    # ---- reliability-weighted consensus
    lg = -rho * s + np.log(delta + EPS)
    lg -= lg.max(1, keepdims=True)
    c = np.exp(lg) * delta; c /= c.sum(1, keepdims=True)
    Dstar = sum(c[:, h:h + 1] * D[h] for h in range(H))
    Ustar = fcm_rule(Dstar, m)
    uncertainty = (c * s).sum(1)
    info = dict(U=Ustar, Uviews=U, V=V, theta=theta, s=s, r=1 - s, xi=xi, mu=mu, eta=eta, c=c,
                uncertainty=uncertainty, J=J_segments[-1], J_segments=J_segments, m=m, iters=t_total,
                J_monotone=bool(all(np.all(np.diff(j[1:]) <= 1e-9 * np.abs(j).max()) for j in J_segments if len(j) > 2)),
                Pi=Pi, kap=kap)
    return Ustar.argmax(1), info
