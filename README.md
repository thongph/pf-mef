# PF-MEF: picture fuzzy multi-evidence assessment for corrupted views in multi-view data

Code, data and per-run results for the paper

> P. H. Thong, H. T. Canh. *Picture-fuzzy multi-evidence assessment for detecting and localising corrupted views in
> incomplete multi-view data.* Submitted to Information Sciences, 2026.

PF-MEF needs no training. For every pair (sample i, view h) it computes a k-NN **typicality** t and a **rejection
degree** ρ from several evidence terms, and turns them into a picture fuzzy triple. It has two outputs:

| Output | Rejection degree | Score |
|---|---|---|
| **PF-MEF-S** (sample level: is sample i an outlier?) | ρ^S = rank mean of {sp, sr} | s_i = 1 − min_h t_ih (1 − ρ^S_ih) |
| **PF-MEF-V** (view level: which view of sample i is corrupted?) | ρ^V = rank mean of {rM, sp, sr} | 1 − t_ih (1 − ρ^V_ih); also μ, η, ξ, π with π = t·ω |

rM = multi-resolution fuzzy consensus, sp = per-view spectral disagreement (HOAD), sr = per-view self-representation
residual (SRLSP). All settings are fixed in advance (see [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)).

Everything in the paper can be checked at three levels of effort:

1. **Read the numbers** (no computation): every run is stored as a CSV in `results_v3/`; the paper's tables are in
   `results_v3/PAPER_TABLES.md` and the pre-registered tests in `results_v3/SUMMARY_v3.md`.
2. **Recompute the tables** from the stored CSVs (seconds): `python paper_tables.py`, `python analyze_v3.py`.
3. **Rerun experiments** from the raw data (one task takes seconds; the whole study takes days on one PC).

---

## 1. Repository layout

```
PF-MEF/
├── README.md               this file
├── requirements.txt
├── src/                    all code (run every command from this folder)
│   ├── pfmef3.py           PF-MEF-S, PF-MEF-V and the frozen PF-MEF (the method)
│   ├── pfscore.py          picture fuzzy scoring, typicality, rank fusion
│   ├── pfcmvc.py           fuzzy consensus clustering used by the rM evidence
│   ├── mvod_baselines.py   HOAD, CrossPred, kNN, iForest, ... (deterministic spectral solver)
│   ├── official_ports.py   Python ports of the official SRLSP.m and LDSR.m
│   ├── ncmod_wrap.py       NCMOD (official code in ../third_party/ncmod_official)
│   ├── rcpmod_bench.py     RCPMOD (official code in ../third_party/rcpmod_official)
│   ├── methods.py          other competitors (SCoNE, PyOD LOF/ECOD/COPOD, ...)
│   ├── inject.py           outlier injection: settings s1-s6, view mismatch, missing views
│   ├── data.py             data loader and the data-set groups
│   ├── get_data.py         downloads the 25 sets of groups dev, A, B, C (already included)
│   ├── get_data_E.py       builds the 9 sets of group E
│   ├── check_data.py       checks every .mat file against data/DATA_SHA256.txt
│   ├── dev_abl.py          development ablation (choice of ρ^S)
│   ├── dev_loc_v3.py       development selection of ρ^V (V1-V4)
│   ├── run_v3.py           main experiments: N1 NE N3 N3E NL NH L1 L2 L2E L3 SE
│   ├── run_v3_deep.py      deep competitors: DN DN3 (NCMOD), DR DR3 DRF DRF3 (RCPMOD), DL (LDSR), DT (timing)
│   ├── run_ver4.py         L4: localisation against the number of views
│   ├── within_sample_L2.py within-sample localisation for L2/L2E (Section 7.4)
│   ├── analyze_v3.py       pre-registered tests -> results_v3/SUMMARY_v3.md
│   ├── paper_tables.py     Tables 2, 4-10 and Section 7.4 -> results_v3/PAPER_TABLES.md
│   ├── make_figures.py     Figures 2 and 3 -> figures/
│   ├── quick_check.py      reruns 4-5 stored tasks and compares (about 1 minute)
│   └── data/               the data sets (.mat), DATA_SHA256.txt, E_manifest.csv
├── results_v3/             one CSV per run (experiment/EXP_dataset_setting_seed.csv) + summaries
├── figures/                figures made by make_figures.py
├── third_party/            vendored official code of NCMOD and RCPMOD, with marked patches
├── tools/portval/          check of the SRLSP/LDSR ports against the original MATLAB code (GNU Octave)
└── docs/                   pre-registration (English) and the original dated documents (Vietnamese)
```

## 2. Installation

Python 3.10 or newer. A CPU is enough; no GPU was used for any result.

```bash
git clone https://github.com/<user>/PF-MEF.git
cd PF-MEF
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` is only needed for NCMOD and RCPMOD (`run_v3_deep.py`, `quick_check.py --deep`); the CPU build is enough:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. `scikit-image` is only needed by
`get_data_E.py`. `tabulate` is needed to write the Markdown summaries.

The stored results were computed with Python 3.13 (Linux) and 3.14 (Windows 11, Intel i9, 24 cores), numpy 2.5,
scipy 1.18, scikit-learn 1.9, pandas 3.0, torch 2.15 (CPU), pyod 3.6.

## 3. Data

All 34 data sets are stored as `src/data/<name>.mat` with `X` = 1 × V cell of n × d_h views and `y` = labels 1..K.

| Group | Role | Data sets |
|---|---|---|
| dev (9) | design and selection only | 3Sources, MSRC-v5, Yale, Prokaryotic, BBCSport, Movies, WebKB, Caltech101-7, Handwritten |
| A (6) | held-out | Reuters-1500, NUS-WIDE, OutdoorScene, 100Leaves, ALOI, MNIST-10k |
| B (6) | held-out | Scene-15, LandUse-21, ORL, BUAA-VisNir, ProteinFold, Wikipedia |
| C (4) | held-out, primary | BDGP, CiteSeer, Cora, ACM |
| E-real (5) | pre-registered confirmatory | COIL20-MV, Fashion-MV, KMNIST-MV, USPS-MV, NG5-MV |
| E-split (4) | pre-registered confirmatory | Yeast, Ecoli, PenDigits, Waveform |

Check the files (n, view dimensions, K and SHA-256):

```bash
cd src
python check_data.py
```

If a file is missing it can be rebuilt from its public source:

```bash
python get_data.py        # dev, A, B, C from public GitHub repositories; each download is checked by SHA-256
python get_data_E.py      # group E from OpenML, Columbia (COIL-20) and figshare (20 Newsgroups); needs scikit-image
```

`get_data_E.py` is deterministic (seed 20261124) and writes `data/E_manifest.csv` with the SHA-256 of the raw
arrays. The sources and licences of the data are those of the original repositories listed at the top of the two
scripts; please cite the original authors when you use a data set.

## 4. Quick check (about 1-2 minutes)

```bash
cd src
python quick_check.py           # N1 BDGP s1, N1 Cora s4, L2 ORL 30 %, L1 BDGP s1
python quick_check.py --deep    # also NCMOD on BDGP (about 1 more minute, needs torch)
```

The script reruns the tasks from the raw data and compares every method's AUROC with the stored CSV. Expected output
ends with `OK` and a maximum difference below 0.01 (we see about 1e-3). Differences up to about 0.01 come from ties
in the k-NN search and from the PCA/BLAS library on data sets with duplicated rows (Cora, CiteSeer, ACM, BDGP,
NG5-MV) or a flat spectrum (BUAA-VisNir). SCoNE, which is not part of the paper's main comparisons, can move more
(up to about 0.04) because of ties.

## 5. Recompute the tables from the stored runs

```bash
cd src
python paper_tables.py      # -> ../results_v3/PAPER_TABLES.md   (Tables 2, 4-10, Section 7.4)
python analyze_v3.py        # -> ../results_v3/SUMMARY_v3.md     (Table 3: pre-registered tests H1-H4, Holm)
python make_figures.py      # -> ../figures/fig_loc_rate.pdf (Fig. 2), fig_views.pdf (Fig. 3)
```

Every cell is mean ± sd over runs (settings × seeds). The statistics are one-sided paired Wilcoxon tests over tasks
with Holm correction over {SRLSP, NCMOD, LDSR, frozen PF-MEF}, and 95 % bootstrap intervals of the mean paired
difference (2000 resamples).

Note: the per-run `.npz` arrays (scores of every sample and view) are not in the repository because of their size.
Two analyses need them: `within_sample_L2.py` (its output `results_v3/within_sample_L2.csv` is included) and the
hesitation / explanation sections of `analyze_v3.py` (L1, L3). Without the `.npz` files `analyze_v3.py` skips
those sections, so rerun L1, L2, L2E, L3 first (Section 6) if you need them.

## 6. Rerun the experiments

All runners skip a task whose CSV already exists, so to rerun something write to a new folder:

```bash
cd src
export PFMEF_RESULTS=../results_rerun        # Windows (cmd): set PFMEF_RESULTS=..\results_rerun
python run_v3.py --jobs 12 --only N1         # then: python paper_tables.py etc. read the same folder
```

`--jobs` is the number of parallel processes (default: half the cores). Set `OMP_NUM_THREADS=1` when running many
jobs. A run can be stopped and restarted at any time; finished tasks are kept. `--skip ALOI,MNIST-10k` leaves out data
sets; `--max-minutes M` stops after M minutes.

| Experiment | Command | What it is | Paper | Runs | Recorded time* |
|---|---|---|---|---|---|
| N1 | `run_v3.py --only N1` | sample level, settings s1-s6, groups C (5 seeds) and A+B (3 seeds) | Tables 4, 5, 6, 10 | 336 | 5 h |
| NE | `run_v3.py --only NE` | sample level, group E (5 seeds) | Tables 2, 3 (H1) | 270 | 9 h |
| N3 | `run_v3.py --only N3` | missing views 15/30/45 %, group C | Table 7 | 72 | < 1 h |
| N3E | `run_v3.py --only N3E` | missing views, group E | Tables 3 (H2), 7 | 162 | 64 h |
| NL, NH | `run_v3.py --only NL,NH` | contamination 5 % and 30 % | Section 7.8 | 288 each | 3-4 h each |
| L1 | `run_v3.py --only L1` | localisation of corrupted views, s1-s6 | Table 8, Sections 7.4, 7.6, App. A | 288 | 18 h |
| L2 | `run_v3.py --only L2` | localisation of mismatched views, 5-50 % | Table 8, Fig. 2 | 192 | 10 h |
| L2E | `run_v3.py --only L2E` | L2 on group E | Tables 3 (H3), 8 | 54 | 1 h |
| L3 | `run_v3.py --only L3` | localisation with missing views | Table 8, App. A | 216 | 15 h |
| SE | `run_v3.py --only SE` | sensitivity: k, κ, PCA, m, K' | Section 7.8 | 1400 | - |
| DN, DN3 | `run_v3_deep.py --only DN,DN3` | NCMOD (official code), complete and missing views | Tables 4, 5, 7 | 288 + 72 | 12 h + 2 h |
| DRF, DRF3 | `run_v3_deep.py --only DRF,DRF3` | RCPMOD (official code), all R_w of the authors' configs | Tables 4, 7 | 72 + 72 | about 120 h each |
| DR, DR3 | `run_v3_deep.py --only DR,DR3` | RCPMOD with the template R_w = 0.25 (kept for transparency) | appendix | 72 + 72 | about 90-100 h each |
| DL | `run_v3_deep.py --only DL` | LDSR on stratified sub-samples (n = 1500) of group C | Tables 4, 9 | 72 | 4 h |
| DT | `run_v3_deep.py --only DT` | timing of NCMOD/RCPMOD on an idle machine | Table 9 | 4 | 1 h |
| L4 | `run_ver4.py --only L4` | localisation against the number of views | Section 7.5, Fig. 3 | - | < 1 h |
| within | `within_sample_L2.py` | within-sample localisation from the L2/L2E `.npz` | Section 7.4 | - | seconds |
| dev | `dev_abl.py`, `dev_loc_v3.py` | development selection of ρ^S and ρ^V | Section 6.2 | - | 1-2 h |

\* Sum of the run times stored in the CSVs, in CPU hours, measured while other jobs ran in parallel; the wall-clock
time is roughly this divided by `--jobs`. RCPMOD and NCMOD dominate the cost.

`run_v3_deep.py` uses 2 processes by default (`--jobs`), because NCMOD and RCPMOD use several threads each.
`run_ver4.py` writes to `src/results/ver4/`; copy `L4_*.csv` into `results_v3/L4/` to use them in `make_figures.py`.

To run a single task from Python:

```python
import run_v3 as R
R.run_task(("N1", "Cora", "s4", 1))        # (experiment, data set, setting, seed) -> CSV in the results folder
R.run_task(("L2", "ORL", "0.3", 0))        # L2: setting = mismatch rate
R.run_task(("N3", "ACM", "0.3|s1", 2))     # N3/L3: setting = "missing rate|setting"
```

### Using PF-MEF on your own data

```python
import numpy as np
from data import preprocess_view          # standardise each feature, PCA to 50 dimensions (as in the paper)
from pfmef3 import evidences, combine

rng = np.random.default_rng(0)
X = [rng.standard_normal((300, 20)), rng.standard_normal((300, 30)), rng.standard_normal((300, 15))]  # n x d_h views
X = [preprocess_view(x) for x in X]
M = np.ones((300, 3), bool); M[:30, 1] = False      # observed mask (n x V); omit M when every view is observed

E = evidences(X, K=4, M=M)                           # K = number of clusters; computes t, r1, rM, sp, sr once
S = combine(E, ("sp", "sr"), ("sp", "sr"))           # PF-MEF-S
V = combine(E, ("sp", "sr"), ("rM", "sp", "sr"))     # PF-MEF-V
S["score"]        # (n,)   sample score, higher = more outlying
V["view"]         # (n, V) view score 1 - t(1 - rho^V); NaN for a missing view
V["mu"], V["eta"], V["xi"], V["pi"]   # picture fuzzy triple and hesitation of every (sample, view) pair
```

The runners use these calls (`run_v3.task_sample`, `run_v3.task_view`; `data.load` applies `preprocess_view`).
The defaults (k = 10, PCA to 50 dimensions, fuzzifier by the Schwämmle-Jensen rule, SRLSP k = 7, HOAD c = 10) are
the locked values.

## 7. Reproducibility notes

- **Stored runs.** `results_v3/<EXP>/<EXP>_<data set>_<setting>_<seed>.csv` holds one row per method with AUC, AP,
  the AUROC per outlier type and the run time. `results_v3/NE/NE_NCMOD_from_verb_final_all.csv` holds NCMOD on group E
  from the earlier group-E runner (same data, corruption and seeds). `results_v3/dev*` hold the development runs.
- **Seeds.** Every task fixes its own generator from (experiment, data set, setting, seed); the injection seeds are
  those of the earlier versions of the study. Group E is built with seed 20261124.
- **Determinism.** PF-MEF, SRLSP, LDSR, HOAD and the other training-free methods are deterministic up to ties
  (see Section 4). The spectral solver uses a fixed start vector and fixed eigenvector signs.
- **RCPMOD** initialises its model before it sets the seed, so two runs with the same seed differ slightly. We report
  R_w = 0.7, the largest value in the authors' own configuration files, fixed before the runs (addendum of
  29/11/2026). "RCPMOD best-R_w (oracle)" chooses R_w with the labels and is only an optimistic bound.
- **Third-party code.** NCMOD and RCPMOD are the authors' official code, vendored in `third_party/` with small
  patches for current library versions; every patch is marked `PATCH` in the code and listed in the folder's README.
- **Ports of MATLAB code.** SRLSP and LDSR are Python ports of the authors' MATLAB code. `tools/portval/portval.py`
  runs the original `.m` files in GNU Octave on the same input and compares (stored result:
  `results_v3/portval_octave.csv`; Spearman ≥ 0.99 on every case; Section 7.9). It needs `octave` on the PATH.
- **Locked files.** The SHA-256 of the method files at the time of the pre-registration are listed in
  `docs/original_vi/MANIFEST_v3.txt`; `pfmef3.py`, `pfscore.py`, `pfcmvc.py`, `inject.py`, `data.py`,
  `official_ports.py`, `mvod_baselines.py` and `dev_loc_v3.py` are unchanged. Check with
  `sha256sum src/pfmef3.py` (Windows: `certutil -hashfile src\pfmef3.py SHA256`).

## 8. Pre-registration

The selection rules, the confirmatory hypotheses H1-H4 and the writing rules were fixed in dated documents before the
runs: [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) (English translation) and `docs/original_vi/` (originals in
Vietnamese, unchanged). They were kept by the authors and not deposited in an external registry.

## 9. Licence and citation

Licence: see `LICENSE`. The code in `third_party/` belongs to its authors and keeps its original terms:
NCMOD (https://github.com/auguscl/NCMOD) and RCPMOD (https://github.com/180400518/RCPMOD). The data sets keep the
terms of their sources.

If you use this code, please cite the paper above (the reference will be updated after publication).

Contact: Hoang Thi Canh (corresponding author), Pham Huy Thong, Hanoi University of Industry (HaUI), Vietnam.
