"""Check that the 34 data sets used in the paper are present and unchanged.

    python check_data.py           # verify every data/*.mat against data/DATA_SHA256.txt and print n, views, K
    python check_data.py --write   # (maintainers) add missing entries to data/DATA_SHA256.txt

Groups (paper, Table 1): development (9), A (6), B (6), C (4), E (9; E-real 5 + E-split 4).
"""
import argparse, hashlib, os
import numpy as np, scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
SUMS = os.path.join(DATA, "DATA_SHA256.txt")
GROUPS = {
    "dev": ["3Sources", "MSRC-v5", "Yale", "Prokaryotic", "BBCSport", "Movies", "WebKB", "Caltech101-7", "Handwritten"],
    "A": ["Reuters-1500", "NUS-WIDE", "OutdoorScene", "100Leaves", "ALOI", "MNIST-10k"],
    "B": ["Scene-15", "LandUse-21", "ORL", "BUAA-VisNir", "ProteinFold", "Wikipedia"],
    "C": ["BDGP", "CiteSeer", "Cora", "ACM"],
    "E-real": ["COIL20-MV", "Fashion-MV", "KMNIST-MV", "USPS-MV", "NG5-MV"],
    "E-split": ["Yeast", "Ecoli", "PenDigits", "Waveform"],
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); a = ap.parse_args()
    ref = {}
    if os.path.exists(SUMS):
        for line in open(SUMS):
            if line.strip():
                h, f = line.split(); ref[f] = h
    bad = 0
    for g, names in GROUPS.items():
        for nm in names:
            f = nm + ".mat"; p = os.path.join(DATA, f)
            if not os.path.exists(p):
                print(f"[MISSING] {g:8s} {nm}  ->  python get_data.py (dev, A, B, C) or python get_data_E.py (E)"); bad += 1; continue
            d = sio.loadmat(p); X = d["X"].ravel(); y = d["y"].ravel()
            info = f"n={len(y)}, views={[x.shape[1] for x in X]}, K={len(np.unique(y))}"
            h = sha256(p)
            if f in ref:
                st = "ok" if ref[f] == h else "SHA DIFFERS"
                bad += st != "ok"
            else:
                st = "no reference"
                if a.write:
                    ref[f] = h; st = "added"
            print(f"[{st}] {g:8s} {nm}: {info}")
    if a.write:
        with open(SUMS, "w") as fo:
            for f in sorted(ref):
                fo.write(f"{ref[f]}  {f}\n")
    print("\nall data sets present and unchanged" if bad == 0 else f"\n{bad} problem(s) found")


if __name__ == "__main__":
    main()
