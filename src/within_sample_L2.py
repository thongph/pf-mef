"""Within-sample localisation for L2 / L2E (mismatch only), from the saved .npz files.

    python within_sample_L2.py
It reads the .npz files of ../results_v3/L2 and L2E (the folder run_v3.py writes to) and writes
../results_v3/within_sample_L2.csv and prints group means (mean ± sd over runs).

Measures, for the samples that have a mismatched view:
  AUROC_in   AUROC of corrupted vs clean pairs, among the observed views of those samples
             (same definition as AUROC_in_outliers in L1/L3);
  top1       share of those samples whose mismatched view gets the highest score
             (ties share the credit; 1/V is chance).
"""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUT = os.environ.get("PFMEF_RESULTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v3")  # PFMEF_RESULTS overrides the results folder   # same as run_v3.py
GROUP = {**{d: "A+B" for d in ["Reuters-1500", "NUS-WIDE", "OutdoorScene", "100Leaves", "ALOI", "MNIST-10k",
                                "Scene-15", "LandUse-21", "ORL", "BUAA-VisNir", "ProteinFold", "Wikipedia"]},
         **{d: "C" for d in ["BDGP", "CiteSeer", "Cora", "ACM"]},
         **{d: "E-real" for d in ["COIL20-MV", "Fashion-MV", "KMNIST-MV", "USPS-MV", "NG5-MV"]},
         **{d: "E-split" for d in ["Yeast", "Ecoli", "PenDigits", "Waveform"]}}
SKIP = {"vmask", "obs", "ptype", "eta", "xi", "pi", "mu", "lab"}

rows = []
for exp in ["L2", "L2E"]:
    for f in sorted(glob.glob(os.path.join(OUT, exp, "*.npz"))):
        z = np.load(f)
        name = os.path.basename(f)[len(exp) + 1:-4]          # e.g. Cora_0.3_1
        parts = name.rsplit("_", 2)
        ds, rate, seed = parts[0], parts[1], parts[2]
        vm = z["vmask"].astype(bool); obs = z["obs"].astype(bool)
        bad = vm.any(1)
        for m in z.files:
            if m in SKIP:
                continue
            sc = z[m].astype(float)
            ok = obs & ~np.isnan(sc) & bad[:, None]
            y = vm[ok].astype(int)
            auc = roc_auc_score(y, sc[ok]) if 0 < y.sum() < len(y) else np.nan
            hits = []
            for i in np.where(bad)[0]:
                o = obs[i] & ~np.isnan(sc[i])
                s = np.where(o, sc[i], -np.inf)
                top = np.flatnonzero(s == s.max())
                hits.append(vm[i, top].mean())
            rows.append(dict(exp=exp, group=GROUP.get(ds, "?"), dataset=ds, rate=float(rate), seed=int(seed),
                             method=m, AUROC_in=auc, top1=np.mean(hits) if hits else np.nan))

if not rows:
    raise SystemExit(f"No .npz files found in {os.path.abspath(os.path.join(OUT, 'L2'))} or L2E. "
                     "Check that run_v3.py wrote its results there.")
print(f"read {len(set((r['exp'], r['dataset'], r['rate'], r['seed']) for r in rows))} runs")
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "within_sample_L2.csv"), index=False)
ms = lambda x: f"{x.mean():.3f}±{x.std(ddof=1):.3f}"
for col in ["AUROC_in", "top1"]:
    print(f"\n{col} (mean ± sd over runs)")
    print(df.groupby(["method", "group"])[col].agg(ms).unstack().to_string())
