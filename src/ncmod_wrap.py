"""Run the official NCMOD (AAAI 2021) on one multi-view data set and return its outlier scores.
Settings as in the authors' total_run.py: batch 20, lr 1e-4, k = 8, module_weight = 1, 10 rounds x 16 epochs,
albation_set = (1, 1) = the FULL model (reconstruction + neighbourhood-consensus loss; mvod_main.run returns knn_auc
for it). NOTE: (0, 1) (consensus loss only) collapses the embeddings to a constant on larger data (AUROC = 0.5);
ver3 E1b used (0, 1) by mistake and is re-run as E1n. Adam, CPU. Input features are min-max scaled to [0, 1]
(the decoder ends with a sigmoid). Score = knn_scores of cal_scores (the one reported by the authors)."""
import os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "ncmod_official"))


def _new_knn2(view_encoded, num_neibs):            # = mvod_main.get_new_knn2 (prints removed)
    from sklearn.neighbors import NearestNeighbors
    num_views = len(view_encoded); num_obj = view_encoded[0].shape[0]
    cal_dis = lambda X, a, b: np.sum((X[a] - X[b]) ** 2)
    neibs_local = [[] for _ in range(num_views)]; kth = [[] for _ in range(num_views)]
    for i in range(num_views):
        _, indices = NearestNeighbors(n_neighbors=num_neibs + 1, algorithm='ball_tree').fit(view_encoded[i]).kneighbors(view_encoded[i])
        for j in range(num_obj):
            ij = list(indices[j])
            if j in ij:
                ij.remove(j)
            else:
                ij = ij[1:]
            neibs_local[i].append(ij); kth[i].append(indices[j, num_neibs])
    weights_global = [[] for _ in range(num_views)]; neibs_global = [[] for _ in range(num_views)]
    for i in range(num_views):
        for j in range(num_obj):
            tmp = []
            for k in range(num_views):
                if k != i:
                    tmp = tmp + neibs_local[k][j]
            tw = []
            for t in tmp:
                dd = cal_dis(view_encoded[i], j, t)
                tw.append(cal_dis(view_encoded[i], j, kth[i][j]) / dd if dd > 1e-8 else 2)
            neibs_global[i].append(tmp); weights_global[i].append(tw)
    return neibs_global, neibs_local, weights_global


def ncmod(X, seed=0, k=8, batch_size=20, lr=1e-4, rounds=10, epochs=16, ablation=(1, 1)):
    import torch, random
    import utils
    from sv_net import Autoencoder
    from sv_trainer import AETrainer
    from my_dataset import MyDataset
    from sklearn.neighbors import NearestNeighbors
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.set_num_threads(1)
    Z = np.hstack(X); Z = (Z - Z.min(0)) / np.maximum(Z.max(0) - Z.min(0), 1e-12)
    dims = [x.shape[1] for x in X]; s = np.cumsum([0] + dims)
    utils.set_num_views(len(X)); utils.set_dim(Z.shape[1])
    with tempfile.TemporaryDirectory() as td:
        np.savetxt(os.path.join(td, "d.csv"), np.hstack([Z, np.zeros((len(Z), 1))]), delimiter=",")
        ds = [MyDataset(root=td + os.sep, dataset_name="d", num_neibs=k, fea_start=int(s[v]), fea_end=int(s[v + 1]))
              for v in range(len(X))]
    nets = [Autoencoder(dims[v]) for v in range(len(X))]
    tr = AETrainer(optimizer_name='adam', lr=lr, n_epochs=epochs, lr_milestones=tuple(()), batch_size=batch_size,
                   weight_decay=1e-6, device=os.environ.get('MV_DEVICE', 'cpu'), n_jobs_dataloader=0)
    enc = [None] * len(X)
    for r in range(rounds):
        for v in range(len(X)):
            nets[v], enc[v], _ = tr.train(r, v, ds[v], nets[v], False, 100, 1, ablation)
        g, l, w = _new_knn2(enc, k)
        for v in range(len(X)):
            ds[v].set_knn(g[v], l[v], w[v])
    E = np.hstack(enc)                                    # = cal_scores: kNN distance sum in the concatenation
    dist, _ = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(E).kneighbors(E)
    return dist.sum(1)
