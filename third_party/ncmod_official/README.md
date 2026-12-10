# NCMOD – vendored official code

Official code of NCMOD (L. Cheng, Y. Wang, X. Liu, "Neighborhood consensus networks for unsupervised multi-view
outlier detection", AAAI 2021), https://github.com/auguscl/NCMOD. Files `sv_net.py`, `sv_trainer.py`,
`my_dataset.py`, `utils.py` are copied from that repository; the licence and copyright are those of the original
authors. Please cite their paper if you use this code.

The training loop and the reported score (`knn_scores`, used for the AUC with `albation_set=(0,1)`) are reproduced
in `../../src/ncmod_wrap.py` from `mvod_main.run`, `get_new_knn2` and `cal_scores`.

Changes (all marked `PATCH` in the code; none changes the model, the loss or the score):

| File | Change | Reason |
|---|---|---|
| my_dataset.py | `self.neibs` and `self.noneibs` initialised | used without initialisation in the released code (crash) |
| my_dataset.py | one debug print removed | output only |
| my_dataset.py (29/11/2026) | the n × n "non-neighbour" lists (`noneibs_global`, `noneibs_local`) are not built | never read anywhere in the official code; O(n²) memory made n ≥ 10 000 impossible |
| sv_trainer.py | unused matplotlib import removed | dependency only |
