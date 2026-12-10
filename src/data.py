"""Loading + preprocessing (identical to rdc/data.py): per view z-score -> PCA 50 if d > 50 -> rescale so that the
average per-feature variance is 1.  Data files are in ./data (format: X = cell of n x d_h views, y = labels)."""
import os
import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA

ROOT = os.environ.get("MV_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
PCA_DIM = 50
DEV = ["3Sources", "MSRC-v5", "Yale", "Prokaryotic", "BBCSport", "Movies", "WebKB", "Caltech101-7", "Handwritten"]
# NEW held-out datasets (never used before 21/11/2026; the 6 old held-out ones are now "used")
HELDOUT2 = ["Scene-15", "LandUse-21", "ORL", "BUAA-VisNir", "ProteinFold", "Wikipedia"]
HELDOUT1 = ["Reuters-1500", "NUS-WIDE", "OutdoorScene", "100Leaves", "ALOI", "MNIST-10k"]
ALL12 = HELDOUT1 + HELDOUT2
HELDOUT3 = ["BDGP", "CiteSeer", "Cora", "ACM"]   # ver_new primary test sets (never used before 22/11/2026)


def load_raw(name):
    d = sio.loadmat(os.path.join(ROOT, name + ".mat"))
    X = [np.asarray(v.toarray() if hasattr(v, "toarray") else v, dtype=np.float64) for v in d["X"].ravel()]
    y = np.asarray(d["y"]).ravel()
    _, y = np.unique(y, return_inverse=True)
    return X, y


def preprocess_view(x, pca_dim=PCA_DIM, seed=0):
    x = np.asarray(x, dtype=np.float64)
    x = x[:, x.std(0) > 1e-12]
    x = (x - x.mean(0)) / x.std(0)
    if x.shape[1] > pca_dim:
        x = PCA(n_components=pca_dim, random_state=seed).fit_transform(x)
    x = x - x.mean(0)
    return x / np.sqrt((x ** 2).sum(1).mean() / x.shape[1])


def load(name):
    X, y = load_raw(name)
    return [preprocess_view(x) for x in X], y
