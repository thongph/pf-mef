"""Download all 25 data sets (9 development + 16 held-out: (6 of ver1/ver2 + 6 new of ver2 from their public GitHub sources and convert them to the format
used by data.py (X = cell of n x d_h views, y = labels 1..K), saved in ./data/<name>.mat.

    python get_data.py            # download + convert + check (skips datasets already present and valid)
    python get_data.py --force    # download again

Sources (public repositories):
  Scene-15, LandUse-21   https://github.com/XLearning-SCU/2021-CVPR-Completer      (data/*.mat)
  ORL, BUAA-VisNir       https://github.com/Jeaninezpp/multi-view-datasets         (1-complete-data/*.mat)
  ProteinFold, Wikipedia https://github.com/ChuanbinZhang/Multi-view-datasets      (*.mat)
Each downloaded file is checked against the SHA-256 of the copy used to design ver2, and the converted data are
checked for size (n, number of views, view dimensions, number of classes).
"""
import argparse, hashlib, os, sys, urllib.request
import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); RAW = os.path.join(DATA, "_raw")
GH = "https://raw.githubusercontent.com/"
CZ = GH + "ChuanbinZhang/Multi-view-datasets/master/"
SRC = {
    # ---- development data sets (design only)
    "3Sources": (CZ + "3Sources.mat", "8a94f0e554c5782bc87561314f1bad8ca206910125734f4dbe2492956528c9ae", "standard", None),
    "MSRC-v5": (CZ + "MSRC-v5.mat", "3b3adfad0b4e484cef1c1ecd64ec887ddde9f7655ed638e2fee1f047ae2c9ff0", "standard", None),
    "Yale": (CZ + "Yale.mat", "ea2f1fe6b3da152245e5140e764f03d1dedd198b52f9f93d5e16118c76f5c154", "standard", None),
    "Prokaryotic": (CZ + "Prokaryotic.mat", "20471598a8c819fb35e94f102cda4300a3b4f2cd185d3cbe0ea06e0349a7ed7c", "standard", None),
    "BBCSport": (CZ + "BBCSport.mat", "98dbf2c405c132cc7e6558fd5da904626e7069915c510392e71baeaf4925d708", "standard", None),
    "Movies": (CZ + "Movies.mat", "7922e27da06361c0d74b5dd6477e6485d1f73a96cf0164e280e5b38864ffcbad", "standard", None),
    "WebKB": (CZ + "WebKB.mat", "a1a3e7c50dac79ade224d556e1ff371a190fbb56c174eadfe05bad74bcec52ea", "standard", None),
    "Caltech101-7": (CZ + "Caltech101-7.mat", "47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e", "standard", None),
    "Handwritten": (CZ + "Handwritten.mat", "6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44", "standard", None),
    # ---- held-out C (ver_new; never used before 22/11/2026)
    "BDGP": (GH + "180400518/RCPMOD/main/bdgp.npz", "e15c37dafa569dca8f49d7d4e34e95097d87104e476d194cdfaf68a4eb49a1d4", "npz", (2500, [1750, 79], 5)),
    "CiteSeer": (CZ + "CiteSeer.mat", "ca42d050f27aa0ae5d23855e93aa8b3bec4fb73ac6487b56c2ea6042d11cd77b", "standard", (3312, [3312, 3703], 6)),
    "Cora": (CZ + "Cora.mat", "6c7ad492ef75f94035eec3bb374cd12c1f56e26db6b7ebcbf873e5863686336f", "drop3", (2708, [2708, 1433, 2706], 7)),
    "ACM": (CZ + "ACM.mat", "026829f1ca80cae76c0298b2cd135dc851b9dfcf927a9550f0db543b9ecfbd89", "drop3", (3025, [1870, 3025, 3025, 3025], 3)),  # name: (url, sha256 of the source file, reader, expected (n, [d_h], K))
    "Reuters-1500": (CZ + "Reuters-1500.mat", "0bead8ba2cd23db97066763c5a6bff601c18522c8124b9ae239020ba418e0c28", "standard", None),
    "NUS-WIDE": (CZ + "NUS-WIDE.mat", "f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84", "standard", None),
    "OutdoorScene": (CZ + "OutdoorScene.mat", "dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498", "standard", None),
    "100Leaves": (CZ + "100Leaves.mat", "4af6d9f6588a720df763580d273dc08014476ac5f64570b0bada8b63b9952f45", "standard", None),
    "ALOI": (CZ + "ALOI.mat", "881eadc282966c16bb3b6b4cd795f851301fe78d5a8cda16d72e0808703ea105", "standard", None),
    "MNIST-10k": (CZ + "MNIST-10k.mat", "57b9fc39779df618a62ad0d0000c765630a9a655d97bc54ac91624e3108fa177", "standard", None),
    "Scene-15": (GH + "XLearning-SCU/2021-CVPR-Completer/main/data/Scene-15.mat",
                 "ec33b5e1f53eea04ccacc8b7bdfc6091ed490b04214eb41fd83c05a0a173221f", "completer", (4485, [20, 59, 40], 15)),
    "LandUse-21": (GH + "XLearning-SCU/2021-CVPR-Completer/main/data/LandUse-21.mat",
                   "6441fc42e84a83729e5a6436f4c1544dcc3fe115558458495b165677a732b67f", "completer", (2100, [20, 59, 40], 21)),
    "ORL": (GH + "Jeaninezpp/multi-view-datasets/master/1-complete-data/ORL.mat",
            "0cac3e92cb02d4cbeb7c97797fe1585256304207cb8b9f27b8e20e066db89991", "transposed", (400, [256] * 4, 40)),
    "BUAA-VisNir": (GH + "Jeaninezpp/multi-view-datasets/master/1-complete-data/buaaRnSp.mat",
                    "47913895b270a21b53bb431ca940088544888ca4373223b6cf167a2a4f681432", "transposed", (1350, [100, 100], 150)),
    "ProteinFold": (GH + "ChuanbinZhang/Multi-view-datasets/master/ProteinFold.mat",
                    "07522212f7fab626684ab07b030b47902a5ae75d1b4215ec947e919dcfe05dcf", "standard", (694, [27] * 12, 27)),
    "Wikipedia": (GH + "ChuanbinZhang/Multi-view-datasets/master/Wikipedia.mat",
                  "6eed8527704611dff921243d86dbec5621312b8c6636086ae3677508b5d3cb03", "standard", (2866, [128, 10], 10)),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path, kind):
    if kind == "npz":
        z = np.load(path); return [np.asarray(z[f"view_{i}"], float).reshape(len(z["labels"]), -1) for i in range(int(z["n_views"]))], z["labels"]
    d = sio.loadmat(path)
    if kind == "drop3":            # view index 3 duplicates view 2 (Cora: identical; ACM: corr 0.996) -> dropped
        X = [v for i, v in enumerate(d["X"].ravel()) if i != 3]
        return [np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64) for x in X], np.asarray(d["y"]).ravel()
    if kind == "completer":
        X, y = list(d["X"].ravel()), d["Y"]
    elif kind == "transposed":
        X, y = [x.T for x in d["data"].ravel()], d["truth"]
    else:
        X, y = list(d["X"].ravel()), d["y"]
    X = [np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64) for x in X]
    return X, np.asarray(y).ravel()


def save(path, X, y):
    _, y = np.unique(y, return_inverse=True)
    C = np.empty((len(X), 1), dtype=object)
    for i, x in enumerate(X):
        C[i, 0] = x
    sio.savemat(path, {"X": C, "y": y.reshape(-1, 1) + 1}, do_compression=True)


def check(path, exp):
    d = sio.loadmat(path); X = d["X"].ravel(); y = d["y"].ravel()
    got = (len(y), [x.shape[1] for x in X], len(np.unique(y)))
    if exp is None:                                   # SHA-256 of the source already checked
        return all(x.shape[0] == len(y) for x in X), got
    ok = got == (exp[0], exp[1], exp[2]) and all(x.shape[0] == exp[0] for x in X)
    return ok, got


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True); bad = []
    for name, (url, h, kind, exp) in SRC.items():
        out = os.path.join(DATA, name + ".mat")
        if not a.force and os.path.exists(out) and check(out, exp)[0]:
            print(f"[ok]   {name}: already present"); continue
        raw = os.path.join(RAW, os.path.basename(url))
        if a.force or not os.path.exists(raw) or sha256(raw) != h:
            print(f"[get]  {name}: {url}", flush=True)
            try:
                urllib.request.urlretrieve(url, raw)
            except Exception as e:
                print(f"[FAIL] {name}: download error {e!r}"); bad.append(name); continue
        if sha256(raw) != h:
            print(f"[FAIL] {name}: SHA-256 differs from the file used to design ver2 (source changed?)"); bad.append(name); continue
        if exp is None:                               # already in the X/y format of data.py (may be sparse): copy
            import shutil; shutil.copy(raw, out)
        else:
            X, y = read(raw, kind); save(out, X, y)
        ok, got = check(out, exp)
        print(f"[{'ok' if ok else 'FAIL'}]   {name}: n={got[0]}, views={got[1]}, K={got[2]}")
        if not ok:
            bad.append(name)
    if bad:
        print("\nNot ready:", ", ".join(bad)); sys.exit(1)
    print("\nAll held-out datasets are ready in", DATA)


if __name__ == "__main__":
    main()
