# Pre-registration of the PF-MEF v3 study (English translation)

The originals, in Vietnamese and unchanged, are in [`original_vi/`](original_vi):
`PREREG_PFMEF_v3.md` (27/11/2026, 11:00 UTC+7), `ADDENDUM_PREREG_2026-11-29.md` (29/11/2026, 19:45 UTC+7),
`LOCK_CONFIG_v3.md` and `MANIFEST_v3.txt` (27/11/2026). This file is a faithful translation; where the two differ,
the original is authoritative. The documents were kept by the authors and were not deposited in an external registry.

---

## Part 1 – PREREG_PFMEF_v3 (27/11/2026, written before any v3 run)

Written **before** every run of version 3. None of the experiments below had been run. The only exception is the
sample-level ablation on the development sets (`results_v3/dev/dev_abl_*.csv`, available since 23/11); it is stated in
Section 1.

Base code: PF-MEF frozen on 22/11. Every code change is recorded with its SHA-256 in `MANIFEST_v3.txt`.

### 1. Two outputs and the selection rule (development sets only)

Notation: t = k-NN typicality; the rejection evidences, each ranked to [0, 1] over the observed pairs:
- r1 = single-resolution fuzzy conflict (K' = K; cluster + local term), i.e. the e^fz evidence of the frozen PF-MEF;
- rM = multi-resolution fuzzy conflict, K' in {K, 2K, 4K, 8K} (cluster + local term);
- sp = per-view spectral disagreement (HOAD);
- sr = per-view self-representation residual (SRLSP).

**Sample-level output (PF-MEF-S).** s_i = 1 − min_h t_ih (1 − ρ^S_ih).
- Candidates: S1 = ρ^S from {r1, sp, sr} (frozen version); S2 = ρ^S from {sp, sr}.
- Rule: choose the candidate with the highest mean AUROC on the development sets (9 sets × 6 settings × 2 seeds,
  protocol of `dev_abl.py`).
- Result known before this file was written: S2 (0.960 vs 0.953 on half a; 0.907 vs 0.902 on half b).
  → **PF-MEF-S = S2.** The paper will state that this ablation was run after the freeze (23/11). The development rule
  selects S2 independently of the test groups, but the authors had seen the group-C results before writing the rule.
  The primary confirmatory test is therefore **group E** (Section 2).

**View-level output (PF-MEF-V).** Picture fuzzy triple for every pair (i, h), using ρ^V.
- Candidates: V1 = {r1, sp, sr} (frozen); V2 = {rM}; V3 = {rM, sp, sr}; V4 = {r1}.
- Rule: choose the candidate with the highest mean AUROC of **ρ^V** on the development sets under 30 % mismatch
  (protocol `dev_loc_v3.py`: 9 sets × 2 seeds). Reason: the rejection degree is designed for mismatched views.
- Tie (difference < 0.005): choose the candidate with fewer evidences; if still tied, V1.
- 1 − μ on s1/s4/s5 of the development sets is reported for transparency and **not** used for the choice.

Both outputs share t (η = 1 − t). All other parameters are those of the frozen version: k = 10; PCA 50; m by the
Schwämmle–Jensen rule; self-representation evidence k = 7, λ = γ1 = 1, γ = 0.1; HOAD c = 10.

### 2. Confirmatory tests (group E)

Data and protocol: E-real (COIL20-MV, Fashion-MV, KMNIST-MV, USPS-MV, NG5-MV) and E-split (Yeast, Ecoli, PenDigits,
Waveform), built by `get_data_E.py` (registered 24/11). Same seeds, same corruption and same imputation for the
competitors as the stages E, B4 and B5 of the earlier group-E runner.

| Hypothesis | Comparison | Criterion for "met" |
|---|---|---|
| H1 (primary) | PF-MEF-S vs SRLSP, sample-level AUROC, E-all | one-sided paired Wilcoxon, Holm over {SRLSP, NCMOD, LDSR, frozen PF-MEF}, p < 0.05 **and** mean difference > 0 |
| H2 | PF-MEF-S vs SRLSP with missing views, E-all | as H1 |
| H3 | ρ^V vs SRLSP-per-view, localisation of mismatched views, E-all | as H1 |
| H4 (secondary) | PF-MEF-S vs NCMOD, LDSR | reported, no criterion |

H1–H4 are reported in full, also when not met. The frozen PF-MEF appears in every table.

### 3. Experiments of stages 1–3 (fixed in advance)

Seeds: the generators of the earlier runners are reused. New experiments use seeds 0–4 unless stated otherwise.

1. **Main tables (C, A+B, C with missing views):** PF-MEF-S, PF-MEF-V (1 − μ), frozen PF-MEF and all earlier
   competitors. Added: sample-level AP; standard deviation; 95 % bootstrap CI over tasks (2000 resamples); Holm.
2. **Additional competitors:**
   - NCMOD on A+B (seeds 0–2) and on C with missing views;
   - RCPMOD on C and on C with missing views (official code, GPU, seeds 0–2);
   - LDSR on C via 3 stratified sub-samples of n = 1500 (seeds 0–2 of the sub-sampling; PF-MEF-S runs on the same
     sub-samples);
   - PyOD LOF, ECOD, COPOD (PyOD defaults; LOF n_neighbors = 20), on concatenated views and as the maximum over views;
   - recent MVOD methods with official code (RNAMOD, MODGD, IAMOD, MODGF, ECMOD, MGFMOD) with the authors' default
     parameters; methods without code are named in the paper.
3. **Localisation:**
   - L1, L2, L3 on A+B and **L2 also on group C**;
   - HOAD-view (= sp) and PF-MEF-V added;
   - DIVIDE, CorreGen (and SURE if code exists) for L2: mismatch score of pair (i, h) = mean over g ≠ h of
     1 − cos(z_i^h, z_i^g) on the trained embedding, authors' default configuration.
4. **Non-PFS two-score combinations:**
   - view level: 1 − t; ρ; max(1 − t, ρ); mean; rank sum (rank(1 − t) + rank(ρ))/2;
   - sample level: the maximum over views of each;
   - compared with the picture fuzzy combination 1 − t(1 − ρ). Reported, no criterion.
5. **Hesitation (concept only; the score does not change):**
   - sd_ih = standard deviation of the evidence ranks inside ρ^V; m_ih = 1 − (V_i − 1)/(V − 1);
     ω_ih = min(1, max(2·sd_ih, m_ih)); π_ih = t·ω, μ = t(1 − ω)(1 − ρ), ξ = t(1 − ω)ρ, η = 1 − t (sum 1).
   - The view score stays 1 − t(1 − ρ).
   - Evaluation: localisation AUROC on the pairs with the lowest π, q in {50, 70, 90, 100} %, in L1 and L3 (A+B, C).
   - Criterion "useful": AUROC decreases monotonically in q on at least 2/3 of the data sets in both L1 and L3.
6. **Explanation accuracy (P3):** on the corrupted pairs of L1 (A+B, C), predict "uninformative" if η > ξ, otherwise
   "contradicted". Report accuracy and balanced accuracy; compare with the same rule on raw ranks.
7. **Contamination level:** total 5 % (1/1.5/2.5 %), 15 % (current), 30 % (4/10/16 %), six permutations each;
   mismatch 5, 10, 30, 50 %. Data C and A+B.
8. **Sensitivity of PF-MEF-S / V** on C and B, one parameter at a time: k in {5, 10, 20}; κ in {0.3, 0.5, 0.7};
   PCA in {20, 50, 100}; m in {rule, 1.5, 2}; **K' in {0.5K, 0.75K, K, 1.5K, 2K}** (rounded, at least 2), and K
   estimated by the eigengap of the concatenated views.
9. **Scale:** MNIST with 3 views (n = 1e3 … 7e4) and synthetic data up to 1e5. Time and peak memory.
10. **GPU time:** NCMOD and RCPMOD on the authors' GPU, same group-C data; CPU numbers kept.
11. **Port validation:** original SRLSP.m and LDSR.m (GNU Octave) against the Python ports on identical input:
    3 small development sets × 2 seeds (LDSR: n ≤ 600). Report the Spearman correlation of the scores and |ΔAUROC|.
    Criterion: Spearman ≥ 0.99.

### 4. Writing rules (fixed in advance)

| Result | Wording |
|---|---|
| H1 met | Claim that PF-MEF-S beats SRLSP at sample level, with effect size and CI |
| H1 not met | "on par with the strongest training-free detector"; no claim of superiority |
| H2 met | Keep "most robust training-free method under missing views" |
| RCPMOD better with missing views | Drop "most accurate under missing views"; use "training-free" and the CPU/GPU time ratio |
| H3 met | "best training-free localiser of mismatched views" |
| DIVIDE/CorreGen better in L2 | State it; stress the two kinds of corruption and that no training is needed |
| Item 5 not met | Remove the hesitation degree from the contributions; appendix only |

---

*Status note added by the authors on 10/12/2026. It is not part of the pre-registration and is not a translation.*
Planned items that were not run, and why (the paper gives the same reasons in Sections 6.4, 7.7 and 8):

- Item 2, recent MVOD methods. The plan covers only methods with official code. We found official code only for
  ECMOD (its paper points to a public repository); MODGD, IAMOD, MODGF, RNAMOD and MGFMOD were therefore not run.
  ECMOD trains a network in every run. On the CPU-only machine of this study the two deep competitors that were run
  (NCMOD and RCPMOD) already took most of the computing time, so ECMOD was not added.
- Item 3, DIVIDE, CorreGen and SURE for L2. These are deep clustering models that must be trained for every data set
  and run; they were not run for the same reason of computing time.
- Item 9, scale study. Not run; the largest data set in the study is ALOI (n = 10 800).
- Item 10, GPU timing. No GPU was available; all reported times are CPU times. RCPMOD (item 2) was run on the CPU
  with the official code.

---

## Part 2 – Addendum on RCPMOD (29/11/2026, 19:45, written before the DRF/DRF3 runs)

**Reason (diagnosis; labels were not used to choose anything).**
- DR/DR3 ran RCPMOD on group C with the authors' Scene_15 template configuration (their BDGP configuration does not
  run with `model.py`).
- On CiteSeer, Cora and ACM the results were close to chance and attribute outliers were fully inverted (AUROC 0.0).
  On BDGP (RCPMOD's own data) the result was normal (0.918).
- RCPMOD's final score = Rw · minmax(reconstruction error) + minmax(contrastive score) (`evaluation.cal_final_scores`).
  The authors set Rw per data set: 0.25 (Scene_15, BDGP), 0.5 (Fashion), 0.6 (LandUse_21), 0.7 (Handwritten). The
  template uses Rw = 0.25.
- Quick test on Cora (s1, seed 0, 10 epochs): Rw 0.25 → AUROC 0.699 (attribute 0.0); Rw 0.7 → 0.790 (attribute
  0.715); Rw 2.0 → 0.829 (attribute 1.0).
- Per-feature min-max scaling does **not** fix it (attribute still 0.0) → that route was dropped.

**Additional experiments (post hoc, stated in the paper).**
- DRF (= DR) and DRF3 (= DR3): same data, same seeds. One RCPMOD training gives the scores for **every Rw in the
  authors' configurations**: {0.25, 0.5, 0.6, 0.7}. Checked: recomputing Rw = 0.25 reproduces the original scores
  exactly.
- **Main comparison in the paper: RCPMOD with Rw = 0.7**, the largest value the authors use, fixed in advance and not
  chosen with labels.
- Also reported: "RCPMOD best-Rw (oracle)", the best Rw per task **chosen with labels**, only as an optimistic upper
  bound for RCPMOD, never used to conclude that PF-MEF wins.
- The earlier DR/DR3 (Rw = 0.25) are kept and reported with this explanation.
- Writing rules: if RCPMOD with Rw = 0.7 beats PF-MEF-S on C (one-sided Wilcoxon, p < 0.05), the paper says so and
  drops every claim of beating RCPMOD; if only the oracle is better, the paper says "RCPMOD can be competitive if Rw is
  tuned with labels, which is not possible without supervision".
- Note: the RCPMOD code initialises the model before setting the seed, so two runs with the same seed are not
  identical.

---

## Part 3 – Locked configuration (LOCK_CONFIG_v3, 27/11/2026)

- PF-MEF-S (sample level): ρ^S = {sp, sr}  [development ablation: 0.960 vs 0.953 (half a), 0.907 vs 0.902 (half b)].
- PF-MEF-V (view level): ρ^V = {rM, sp, sr} = V3.
  Development, 30 % mismatch, AUROC of ρ: V1 0.7992 | V2 0.7919 | V3 0.8122 | V4 0.7553 (V3 − V1 = 0.013 > 0.005).
  (Reported, not used for the choice) 1 − μ: s1 V3 0.9235 vs V1 0.9201; s4 0.9146 vs 0.9100; s5 0.9705 vs 0.9692;
  mismatch 0.7615 vs 0.7508.
- Code: `pfmef3.py` reproduces the frozen PF-MEF exactly (difference 0.0 with complete and with missing views).
  SHA-256 `95d8b432…48077f`… see `original_vi/LOCK_CONFIG_v3.md`; the file in `src/` has this hash.
- Development results: `results_v3/dev/devloc_*.csv`.
- Re-check after making HOAD deterministic (27/11): the development table agrees to 4 digits
  (`results_v3/dev_recheck`), so the choice V3 is unchanged.

`MANIFEST_v3.txt` lists the SHA-256 of every source file on 27/11/2026. `mvod_baselines.py` was replaced on that day
by a version with a fixed `eigsh` start vector and fixed eigenvector signs, so HOAD and the spectral evidence are
deterministic on every machine. The method files (`pfmef3.py`, `pfscore.py`, `pfcmvc.py`, `inject.py`, `data.py`,
`official_ports.py`, `mvod_baselines.py`, `dev_loc_v3.py`) in this repository still have the listed hashes. The
runners (`run_v3.py`, `run_v3_deep.py`, `rcpmod_bench.py`, `analyze_v3.py`) were extended later (new experiments,
the RCPMOD R_w grid of Part 2, English messages); they do not change the method.
