# RCPMOD – vendored official code

Official code of RCPMOD ("Regularized contrastive partial multi-view outlier detection", ACM Multimedia 2024),
https://github.com/180400518/RCPMOD. The files are copied from that repository; the licence and copyright are those
of the original authors. Please cite their paper if you use this code. The original README of the authors is kept
below.

It is called from `../../src/rcpmod_bench.py`, which uses the authors' Scene_15 template configuration (their BDGP
configuration does not run with `model.py`) and computes the final score for every R_w of the authors' configuration
files, {0.25, 0.5, 0.6, 0.7} (see `docs/PREREGISTRATION.md`, Part 2). `rcpmod_bench.py` replaces the logging-only
imports (tensorboard, munkres) by empty stubs.

Changes (all marked `PATCH` in the code; none changes the model, the loss or the score):

| File | Change | Reason |
|---|---|---|
| datasets.py | `sparse.csr_matrix(...).A` → `.toarray()` | `.A` was removed in recent SciPy |
| model.py (01/12/2026), 3 places | `.squeeze()` → `.reshape(-1)` | `squeeze()` returns a 0-d tensor when a batch has exactly one element, which crashed `torch.cat` ("Tensors must have same number of dimensions"); otherwise identical |

Known property of the official code: the model is initialised before the seed is set, so two runs with the same
seed are not identical.

---

## Original README of the authors

This repo contains the code of ACMMM 2024 "Regularized Contrastive Partial Multi-view Outlier Detection".

The hyper-parameters and the training options (including the missing rate and the outlier rate) are defined in
configure.py. The BDGP, LandUse-21, Scene-15 and Handwritten data sets are in the authors' repository. Requirements
listed by the authors: pytorch 2.0.1, scikit-learn 1.3.1, numpy 1.19.5. Usage in the authors' repository:
`python run.py --dataset 1 --print_num 5 --test_time 5` (1-5 = Scene-15, LandUse_21, BDGP, Handwritten, Fashion).
(`run.py` is not part of this copy; the benchmark calls the model through `src/rcpmod_bench.py`.)
