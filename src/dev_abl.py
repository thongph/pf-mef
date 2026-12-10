import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from data import load; from inject import mvod_inject, SETTINGS
from pfscore import pf_mef
rows = []
for nm in sys.argv[1].split(","):
    X0, y = load(nm); K = len(np.unique(y))
    for st, rates in SETTINGS.items():
        for s in range(2):
            X, lab, vm, typ = mvod_inject(X0, y, rates, np.random.default_rng(7000 + 100 * s + int(st[1])))
            for m, kw in [("PF-MEF", {}), ("MEF -fuzzy", dict(use=("spec", "sr")))]:
                rows.append(dict(dataset=nm, setting=st, seed=s, method=m, AUC=A(lab, pf_mef(X, K, s, **kw)["score"])))
    print(nm, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
