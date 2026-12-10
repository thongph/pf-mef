"""PREREG section 1: choose rho^V on dev (mm0.3); same generators as dev_loc_mef.py."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from data import load; from inject import mvod_inject, mismatch, SETTINGS
from pfmef3 import evidences, combine
CAND = {"V1": ("r1", "sp", "sr"), "V2": ("rM",), "V3": ("rM", "sp", "sr"), "V4": ("r1",)}
rows = []
nm = sys.argv[1]
X0, y = load(nm); K = len(np.unique(y))
for sc_name, gen in [(st, lambda s, st=st: mvod_inject(X0, y, SETTINGS[st], np.random.default_rng(7000 + 100 * s + int(st[1])))[::2]) for st in ["s1", "s4", "s5"]] + \
                    [("mm0.3", lambda s: mismatch(X0, 0.3, np.random.default_rng(4000 + s)))]:
    for s in range(2):
        X, vm = gen(s)
        E = evidences(X, K, s)
        for c, u in CAND.items():
            o = combine(E, v_use=u)
            rows.append(dict(dataset=nm, scen=sc_name, seed=s, cand=c, AUC_rho=A(vm.ravel(), o["rho"].ravel()), AUC_view=A(vm.ravel(), o["view"].ravel())))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(nm, "done", flush=True)
