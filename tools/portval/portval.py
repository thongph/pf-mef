"""PREREG 3.11: original MATLAB code (GNU Octave, perfcurve replaced by returning the score) vs Python port."""
import os, sys, subprocess, numpy as np, scipy.io as sio, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src")); os.chdir(HERE)
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A
from data import load; from inject import mvod_inject, SETTINGS
from official_ports import srlsp_official, ldsr_official
rows = []
for nm in ["3Sources", "MSRC-v5", "Yale"]:
    X0, y = load(nm)
    for s in (0, 1):
        X, lab, vm, typ = mvod_inject(X0, y, SETTINGS["s1"], np.random.default_rng(7000 + 100 * s + 1))
        Xc = np.empty((1, len(X)), object); Xt = np.empty((1, len(X)), object)
        for v, x in enumerate(X):
            Xc[0, v] = x; Xt[0, v] = x.T
        sio.savemat("in.mat", dict(X=Xc, Xt=Xt, lab=lab.astype(float)))
        subprocess.run(["octave", "--no-gui", "-q", "--eval",
                        "addpath('m'); load in.mat; s1 = SRLSP_s(X, lab, 7, 1, 1, 0.1); s2 = LDSR_s(Xt, lab, 0.01, 1, 1); save('-v7','out.mat','s1','s2');"],
                       check=True, capture_output=True)
        o = sio.loadmat("out.mat"); m1, m2 = o["s1"].ravel(), o["s2"].ravel()
        p1 = srlsp_official(X, 7, 1.0, 1.0, 0.1); p2 = ldsr_official(X)
        for meth, a, b in [("SRLSP", m1, p1), ("LDSR", m2, p2)]:
            rows.append(dict(dataset=nm, seed=s, method=meth, spearman=spearmanr(a, b)[0], max_rel_diff=np.max(np.abs(a - b)) / np.max(np.abs(a)),
                             AUC_matlab=A(lab, a), AUC_python=A(lab, b)))
        print(rows[-2:], flush=True)
d = pd.DataFrame(rows); d["dAUC"] = (d.AUC_matlab - d.AUC_python).abs(); d.to_csv("portval.csv", index=False); print(d.round(6).to_string())
