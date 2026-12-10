"""Group E (PF-RSR v2 final held-out test, PRE-REGISTERED 24/11/2026; never used for any design decision).
Builds 9 data sets deterministically and writes data/<name>.mat (X = cell of views, y = labels 1..K) and
data/E_manifest.csv (n, view dimensions, K, SHA-256 of the raw arrays, source).

  E-real (5): real multi-view data, each view = a DIFFERENT feature extractor on the same raw object
    COIL20-MV   COIL-20 processed (1440 x 20 classes)            views: intensity 32x32, HOG, LBP grid, Gabor bank
    Fashion-MV  Fashion-MNIST (OpenML), 400 / class = 4000       views: intensity, HOG, LBP grid, Gabor bank
    KMNIST-MV   Kuzushiji-MNIST (OpenML), 400 / class = 4000     views: intensity, HOG, LBP grid, Gabor bank
    USPS-MV     USPS (OpenML), 400 / class = 4000                views: intensity, HOG, LBP grid, Gabor bank
    NG5-MV      20 Newsgroups, 5 groups x 300 docs = 1500        views: word TF-IDF, char 3-5-gram TF-IDF, word-bigram TF-IDF
  E-split (4): single-view OpenML data, features split into V contiguous views (LDSR / SCoNE protocol)
    Yeast (V=2), Ecoli (V=2), PenDigits (300 / class, V=4), Waveform (1000 / class, V=4)
Excluded on purpose (overlap with data already used): ORL/Olivetti (group B), BBC4view (= BBC Sport, dev), MNIST-4 /
NUS-WIDE-Object / Caltech101-20/-all / Reuters (subsets or supersets of used sets), mfeat/UCI digits (= Handwritten).

    pip install scikit-image        (once)
    python get_data_E.py            # needs internet: openml.org, cs.columbia.edu, ndownloader.figshare.com (20NG)
A data set that cannot be built is reported and EXCLUDED (never replaced post hoc).
"""
import os, io, sys, hashlib, zipfile, urllib.request
import numpy as np, scipy.io as sio, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); RAW = os.path.join(DATA, "_raw")
SEED = 20261124
E_REAL = ["COIL20-MV", "Fashion-MV", "KMNIST-MV", "USPS-MV", "NG5-MV"]
E_SPLIT = ["Yeast", "Ecoli", "PenDigits", "Waveform"]
E_ALL = E_REAL + E_SPLIT
COIL_URLS = ["https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip",
             "http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip"]
NG_CATS = ["comp.graphics", "rec.sport.hockey", "sci.med", "soc.religion.christian", "talk.politics.guns"]
SPLIT = {"Yeast": ("yeast", 2, None), "Ecoli": ("ecoli", 2, None), "PenDigits": ("pendigits", 4, 300), "Waveform": ("waveform-5000", 4, 1000)}
IMG = {"Fashion-MV": "Fashion-MNIST", "KMNIST-MV": "Kuzushiji-MNIST", "USPS-MV": "usps"}


# ------------------------------------------------------------------------------------------------- image views
def _resize(img, s=32):
    from skimage.transform import resize
    return resize(img, (s, s), anti_aliasing=True, preserve_range=True)


def image_views(imgs):
    """imgs: (n, h, w) grey images in [0, 1]. Returns 4 views (intensity, HOG, LBP grid, Gabor bank)."""
    from skimage.feature import hog, local_binary_pattern
    from skimage.filters import gabor_kernel
    from scipy.ndimage import convolve
    I = np.stack([_resize(im) for im in imgs])                                   # n x 32 x 32
    v_int = I.reshape(len(I), -1)
    v_hog = np.stack([hog(im, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True) for im in I])
    def lbp_grid(im):
        L = local_binary_pattern((im * 255).astype(np.uint8), P=8, R=1, method="uniform")   # values 0..9
        return np.concatenate([np.bincount(L[a:a + 8, b:b + 8].astype(int).ravel(), minlength=10) / 64.0
                               for a in range(0, 32, 8) for b in range(0, 32, 8)])
    v_lbp = np.stack([lbp_grid(im) for im in I])                                 # 16 cells x 10 bins = 160
    ks = [np.real(gabor_kernel(f, theta=t)) for f in (0.1, 0.25, 0.4) for t in np.arange(4) * np.pi / 4]
    def gab(im):
        out = []
        for k in ks:
            R = np.abs(convolve(im, k, mode="reflect"))
            out += [R[a:a + 16, b:b + 16].mean() for a in (0, 16) for b in (0, 16)] + [R.std()]
        return np.array(out)
    v_gab = np.stack([gab(im) for im in I])                                      # 12 filters x 5 = 60
    return [v_int, v_hog, v_lbp, v_gab]


def balanced(y, per, rng):
    idx = np.concatenate([rng.choice(np.where(y == c)[0], min(per, (y == c).sum()), replace=False) for c in np.unique(y)])
    return np.sort(idx)


def build_coil():
    os.makedirs(RAW, exist_ok=True); z = os.path.join(RAW, "coil-20-proc.zip")
    if not os.path.exists(z):
        for u in COIL_URLS:
            try:
                urllib.request.urlretrieve(u, z); break
            except Exception as e:
                print("   [retry]", u, repr(e)[:100])
    from skimage.io import imread
    imgs, y = [], []
    with zipfile.ZipFile(z) as f:
        for nm in sorted(n for n in f.namelist() if n.lower().endswith(".png")):
            base = os.path.basename(nm)                                          # obj<k>__<pose>.png
            imgs.append(imread(io.BytesIO(f.read(nm))).astype(float) / 255.0); y.append(int(base[3:base.index("__")]) - 1)
    imgs, y = np.stack(imgs), np.array(y)
    return image_views(imgs), y, imgs.reshape(len(imgs), -1), "COIL-20 processed (Columbia)"


def build_openml_images(oml):
    from sklearn.datasets import fetch_openml
    b = fetch_openml(name=oml, version=1, as_frame=False, parser="auto")
    X = np.asarray(b.data, float); y = pd.factorize(np.asarray(b.target))[0]
    idx = balanced(y, 400, np.random.default_rng(SEED)); X, y = X[idx], y[idx]
    s = int(round(np.sqrt(X.shape[1]))); X = (X - X.min()) / (X.max() - X.min() + 1e-12)
    return image_views(X.reshape(-1, s, s)), y, X, f"OpenML {oml} (400/class, seed {SEED})"


def build_ng():
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import TfidfVectorizer
    b = fetch_20newsgroups(subset="all", categories=NG_CATS, remove=("headers", "footers", "quotes"), shuffle=False)
    docs = np.array(b.data, dtype=object); y = np.asarray(b.target)
    ok = np.array([len(d.split()) >= 20 for d in docs]); docs, y = docs[ok], y[ok]
    idx = balanced(y, 300, np.random.default_rng(SEED)); docs, y = list(docs[idx]), y[idx]
    v1 = TfidfVectorizer(max_features=2000, stop_words="english", min_df=2).fit_transform(docs).toarray()
    v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=2000, min_df=2).fit_transform(docs).toarray()
    v3 = TfidfVectorizer(ngram_range=(2, 2), max_features=2000, stop_words="english", min_df=2).fit_transform(docs).toarray()
    raw = np.frombuffer("\x00".join(docs).encode("utf-8"), dtype=np.uint8)
    return [v1, v2, v3], y, raw, f"20 Newsgroups {NG_CATS} (300/class, seed {SEED})"


def build_split(name):
    from sklearn.datasets import fetch_openml
    oml, V, per = SPLIT[name]
    b = fetch_openml(name=oml, version=1, as_frame=True, parser="auto")
    X = b.data.select_dtypes(include=[np.number]).astype(float).to_numpy(); y = pd.factorize(b.target)[0]
    keep = ~np.isnan(X).any(1); X, y = X[keep], y[keep]
    if per is not None:
        idx = balanced(y, per, np.random.default_rng(SEED)); X, y = X[idx], y[idx]
    X = X[:, X.std(0) > 1e-12]
    return [X[:, bl] for bl in np.array_split(np.arange(X.shape[1]), V)], y, X, f"OpenML {oml} (V={V}{'' if per is None else f', {per}/class'})"


def save(name, views, y, raw, src, man):
    C = np.empty((len(views), 1), dtype=object)
    for v, x in enumerate(views):
        C[v, 0] = np.asarray(x, float)
    sio.savemat(os.path.join(DATA, name + ".mat"), {"X": C, "y": (np.asarray(y) + 1).reshape(-1, 1)}, do_compression=True)
    h = hashlib.sha256(np.ascontiguousarray(raw).tobytes() + np.asarray(y).astype(np.int64).tobytes()).hexdigest()
    man.append(dict(name=name, group="E-real" if name in E_REAL else "E-split", n=len(y), dims=str([x.shape[1] for x in views]),
                    V=len(views), K=len(np.unique(y)), sha256_raw=h, source=src))
    print("[ok]  ", name, "n =", len(y), "dims =", [x.shape[1] for x in views], "K =", len(np.unique(y)), flush=True)


def main():
    os.makedirs(DATA, exist_ok=True); man = []
    builders = {"COIL20-MV": build_coil, "NG5-MV": build_ng, **{k: (lambda o=v: build_openml_images(o)) for k, v in IMG.items()},
                **{k: (lambda k=k: build_split(k)) for k in E_SPLIT}}
    failed = []
    for name in E_ALL:
        if os.path.exists(os.path.join(DATA, name + ".mat")) and "--force" not in sys.argv:
            print("[ok]  ", name, "already present"); continue
        try:
            save(name, *builders[name](), man)
        except Exception as e:
            print("[FAIL]", name, repr(e)[:300], flush=True); failed.append(name)
    if man:
        f = os.path.join(DATA, "E_manifest.csv")
        (pd.concat([pd.read_csv(f), pd.DataFrame(man)]) if os.path.exists(f) else pd.DataFrame(man)).drop_duplicates("name", keep="last").to_csv(f, index=False)
    if failed:
        print("\nNOT BUILT (will be EXCLUDED and reported, per pre-registration):", failed)


if __name__ == "__main__":
    main()
