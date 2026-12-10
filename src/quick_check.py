"""Quick reproducibility check (about 1-3 minutes on a laptop CPU).

Re-runs a few stored tasks from scratch and compares every method's AUROC with the CSV shipped in ../results_v3.

    python quick_check.py            # sample level (BDGP, Cora) + view level (ORL, BDGP)
    python quick_check.py --deep     # also NCMOD on BDGP (needs PyTorch, about 1 more minute)

A difference up to about 0.01 can occur on data sets with duplicated rows (Cora, CiteSeer, ACM, BDGP, NG5) or a
flat PCA spectrum (BUAA-VisNir): ties in the k-NN search and the PCA solver depend on the BLAS library. All other
values should agree to about 1e-6. The pass/fail test uses the methods reported in the paper's main comparisons.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import run_v3 as R  # noqa: E402

TOL = 0.01


def compare(t, rows, key):
    f = R.fname(t) + ".csv"
    if not os.path.exists(f):
        print(f"  (no stored file {os.path.basename(f)}; skipped)")
        return []
    ref = pd.read_csv(f).set_index("method")[key]
    new = pd.DataFrame(rows).set_index("method")[key]
    out = []
    for m in new.index:
        if m in ref.index and np.isfinite(ref[m]) and np.isfinite(new[m]):
            out.append((t[0], t[1], m, ref[m], new[m], abs(ref[m] - new[m])))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--deep", action="store_true"); a = ap.parse_args()
    res = []
    for t in [("N1", "BDGP", "s1", 0), ("N1", "Cora", "s4", 1)]:
        t0 = time.time(); rows, _ = R.task_sample(*t)
        print(f"{t}: {time.time() - t0:.0f} s"); res += compare(t, rows, "AUC")
    for t in [("L2", "ORL", "0.3", 0), ("L1", "BDGP", "s1", 0)]:
        t0 = time.time(); rows, _ = R.task_view(*t)
        print(f"{t}: {time.time() - t0:.0f} s"); res += compare(t, rows, "AUROC")
    if a.deep:
        import run_v3_deep as D
        t = ("DN", "BDGP", "s1", 0)
        t0 = time.time(); rows, _ = D.task(t)
        print(f"{t}: {time.time() - t0:.0f} s")
        f = D.fname(t) + ".csv"
        if os.path.exists(f):
            ref = pd.read_csv(f).set_index("method")["AUC"]
            for r in rows:
                if r["method"] in ref.index:
                    res.append(("DN", "BDGP", r["method"], ref[r["method"]], r["AUC"], abs(ref[r["method"]] - r["AUC"])))
    df = pd.DataFrame(res, columns=["exp", "dataset", "method", "stored", "recomputed", "abs_diff"])
    pd.set_option("display.width", 200)
    key = df[df.method.isin(["PF-MEF-S", "PF-MEF", "SRLSP", "PF-MEF-V", "PF-MEF-V rho", "SRLSP-view", "NCMOD"])]
    print(key.round(4).to_string(index=False))
    bad = key[key.abs_diff > TOL]
    other = df[~df.index.isin(key.index)]
    print(f"\nMethods of the paper: {len(key)} values, max |diff| = {key.abs_diff.max():.2e}; {len(bad)} above {TOL}.")
    print(f"Other competitors: {len(other)} values, max |diff| = {other.abs_diff.max():.2e} "
          f"({other.loc[other.abs_diff.idxmax(), 'method']} on {other.loc[other.abs_diff.idxmax(), 'dataset']}; "
          "SCoNE samples 16 points per ensemble member, so ties on data with duplicated rows can move it more).")
    if len(bad):
        print(bad.round(4).to_string(index=False))
    print("OK" if len(bad) == 0 else "CHECK THE VALUES ABOVE")


if __name__ == "__main__":
    main()
