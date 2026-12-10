"""Corruption scenarios.

mvod_inject: the standard multi-view outlier-detection protocol (Li et al. AAAI'18 LDSR; Ji et al. ICDM'19 MODDIS;
  Hu et al. Inf. Fusion'24 MODGD; RCPMOD 2024; SCoNE AAAI'26).  With V views and disjoint random sample sets:
    attribute outliers        (rate r1): every view replaced by random values;
    class outliers            (rate r2): pairs of samples from DIFFERENT classes swap their features in floor(V/2)
                                         randomly chosen views, other views unchanged;
    class-attribute outliers  (rate r3): pairs swap in floor(V/2) views, the remaining views get random values.
  "Random values" = uniform within each feature's [min, max] of that view (data are injected after preprocessing).
  Returns X, sample labels (1 = outlier), view mask (n x V, True = this (sample, view) was altered), type (0/1/2/3).
mismatch: the earlier "mismatched view" scenario (run_mismatch.py, rng 4000 + seed): one random view of p*n samples
  replaced by another sample's (cyclic derangement).
"""
import numpy as np

SETTINGS = {  # (attribute, class, class-attribute) rates, as in RCPMOD Table 2
    "s1": (0.02, 0.05, 0.08), "s2": (0.02, 0.08, 0.05), "s3": (0.05, 0.02, 0.08),
    "s4": (0.05, 0.08, 0.02), "s5": (0.08, 0.02, 0.05), "s6": (0.08, 0.05, 0.02),
}


def _rand_like(x, rows, rng):
    lo, hi = x.min(0), x.max(0)
    return lo + (hi - lo) * rng.random((len(rows), x.shape[1]))


def _pairs(y, pool, m, rng):
    """m/2 disjoint pairs from `pool` with different labels (greedy random)."""
    pool = list(rng.permutation(pool)); pairs = []
    while len(pairs) * 2 < m and len(pool) >= 2:
        a = pool.pop()
        j = next((t for t in range(len(pool)) if y[pool[t]] != y[a]), None)
        if j is None:
            continue
        pairs.append((a, pool.pop(j)))
    return pairs


def mvod_inject(X, y, rates, rng):
    X = [x.copy() for x in X]; n, V = X[0].shape[0], len(X)
    r1, r2, r3 = rates
    perm = rng.permutation(n)
    n1 = int(round(r1 * n)); n2 = int(round(r2 * n)) // 2 * 2; n3 = int(round(r3 * n)) // 2 * 2
    att = perm[:n1]; rest = perm[n1:]
    p2 = _pairs(y, rest, n2, rng)
    used = {i for p in p2 for i in p}; rest = np.array([i for i in rest if i not in used])
    p3 = _pairs(y, rest, n3, rng)
    lab = np.zeros(n, int); typ = np.zeros(n, int); vmask = np.zeros((n, V), bool)
    for v in range(V):
        X[v][att] = _rand_like(X[v], att, rng)
    lab[att] = 1; typ[att] = 1; vmask[att] = True
    half = V // 2
    for kind, pairs in [(2, p2), (3, p3)]:
        for a, b in pairs:
            sw = rng.choice(V, half, replace=False)
            for v in sw:
                X[v][[a, b]] = X[v][[b, a]]
            for i in (a, b):
                vmask[i, sw] = True
            if kind == 3:
                for v in set(range(V)) - set(sw):
                    X[v][[a, b]] = _rand_like(X[v], [a, b], rng)
                    vmask[[a, b], v] = True
            lab[[a, b]] = 1; typ[[a, b]] = kind
    return X, lab, vmask, typ


def mismatch(X, p, rng):
    X = [x.copy() for x in X]; n, H = X[0].shape[0], len(X)
    idx = rng.choice(n, int(round(p * n)), replace=False)
    hv = rng.integers(0, H, len(idx))
    mask = np.zeros((n, H), bool)
    for h in range(H):
        ids = idx[hv == h]
        if len(ids) < 2:
            continue
        X[h][ids] = X[h][np.roll(ids, 1)].copy()
        mask[ids, h] = True
    return X, mask


def missing_mask(n, V, rate, rng):
    """rate = fraction of samples with at least one missing view; each such sample loses a uniformly random
    number (1 .. V-1) of uniformly chosen views (so every sample keeps >= 1 view)."""
    M = np.ones((n, V), bool)
    for i in rng.choice(n, int(round(rate * n)), replace=False):
        M[i, rng.choice(V, rng.integers(1, V), replace=False)] = False
    return M


def mvod_inject_partial(X, y, rates, M, rng):
    """MVOD protocol on partially observed data (as RCPMOD 2024): swaps only between views observed by BOTH
    samples, pairs need >= floor(V/2) common observed views and >= 2 observed views each; random values only
    in observed views. Unobserved entries are set to 0 (and must be ignored through M)."""
    X = [x.copy() for x in X]; n, V = X[0].shape[0], len(X); half = V // 2
    r1, r2, r3 = rates
    lab = np.zeros(n, int); typ = np.zeros(n, int); vmask = np.zeros((n, V), bool)
    perm = rng.permutation(n)
    att = perm[:int(round(r1 * n))]
    for i in att:
        for v in np.where(M[i])[0]:
            X[v][i] = _rand_like(X[v], [i], rng)[0]
        lab[i] = 1; typ[i] = 1; vmask[i] = M[i]
    pool = [i for i in perm[len(att):] if M[i].sum() >= 2]
    for kind, rate in [(2, r2), (3, r3)]:
        need = int(round(rate * n)) // 2; got = 0
        pool = list(rng.permutation(pool))
        while got < need and len(pool) >= 2:
            a = pool.pop()
            j = next((t for t in range(len(pool)) if y[pool[t]] != y[a] and (M[a] & M[pool[t]]).sum() >= half), None)
            if j is None:
                continue
            b = pool.pop(j)
            common = np.where(M[a] & M[b])[0]
            sw = rng.choice(common, half, replace=False)
            for v in sw:
                X[v][[a, b]] = X[v][[b, a]]
            for i in (a, b):
                vmask[i, sw] = True
                if kind == 3:
                    for v in set(np.where(M[i])[0]) - set(sw):
                        X[v][i] = _rand_like(X[v], [i], rng)[0]; vmask[i, v] = True
                lab[i] = 1; typ[i] = kind
            got += 1
    for v in range(V):
        X[v][~M[:, v]] = 0.0
    return X, lab, vmask, typ


def mean_impute(X, M):
    out = []
    for v, x in enumerate(X):
        x = x.copy(); x[~M[:, v]] = x[M[:, v]].mean(0); out.append(x)
    return out
