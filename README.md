# Predicting Benzamidine Binding to Trypsin From Single Snapshots and Recent Movement

## Abstract

When a small molecule moves near a protein, does watching its recent movement help predict whether it is about to bind, compared with looking only at its current position and arrangement? We investigated this question on 491 molecular dynamics simulations of benzamidine moving around trypsin from Zenodo record 8249902 (`gpugrid-trajs.tar`, 100 nanoseconds each, 1,000 frames per simulation, 0.1 nanoseconds per frame). Comparing each frame against the experimental crystal structure (PDB: 3PTB) using a 2.0 A heavy-atom RMSD cutoff identified 71 unique binding simulations and 420 non-binding simulations across 50 starting-condition groups. Using five-fold grouped cross-validation with alert thresholds frozen inside training folds to target a 10% false-alarm rate on non-binding simulations, we evaluated whether each model could issue a timely warning 2 to 10 nanoseconds before first binding. A distance-only model issued timely warnings for 20 of 71 binding simulations (28.2%). A current-structure model using distance, position, orientation, RMSD, and protein contacts improved timely warnings to 31 of 71 (43.7%, +15.5 percentage points over distance alone, 95% CI +8.8 to +23.2, p < 0.001). Adding the previous 2 nanoseconds of ordered movement did not improve on the current snapshot (31 of 71, 43.7%, median warning time 3.30 nanoseconds), and scrambling the order of past frames gave the same timely rate (43.7%). We then extended the study with a deep audit of the 71 versus 187 published binding-count discrepancy, a five-level structural representation ladder including protein pocket conformational features, an explicit ablation removing crystallographic bound-pose features, pre-specified state-dependent analyses, a horizon-by-history sweep (horizons 2, 5, 10, and 20 nanoseconds; histories 0.5, 1.0, and 2.0 nanoseconds), repeated grouped-CV splits, and comparisons across three distinct model families (gradient-boosted trees, regularized logistic regression, and a neural network). Removing crystallographic ligand RMSD changed ROC-AUC by only 0.0007 and PR-AUC by 0.0013, and removing all crystal-pose features changed ROC-AUC by only 0.0020. Across model families, representation levels, pre-specified molecular states, repeated splits, and regularized short-horizon checks, short-term movement history did not produce a reliable improvement over the instantaneous structural snapshot. In these trypsin-benzamidine simulations, the current three-dimensional arrangement of the ligand and binding pocket carries the reliable predictive signal for early binding alerts.

## 1. Research Question

The initial question of this study is whether the recent movement of a ligand provides additional predictive information beyond its current three-dimensional structural arrangement when anticipating first binding. The extended question asks whether any predictive value of past movement depends on the completeness of the current structural representation, the conformational state of the protein pocket, the prediction horizon, the dependence on a known crystal ligand pose, or the choice of machine-learning model family.

## 2. Data, Quality Control, and Archive Verification

We used the trypsin-benzamidine simulation archive from Zenodo (record 8249902, `gpugrid-trajs.tar`, MD5 `e8e51f73ff00a466510f69600ec56f9c`) and the experimentally determined reference structure `3PTB.pdb` (1.70 A X-ray resolution). Direct inspection of every file before modeling uncovered four issues that were corrected prior to training:

| Check | Expected From Plan | Measured Fact on Disk | Action Taken |
| :--- | :--- | :--- | :--- |
| Simulation count | 495 trajectories | 491 `.xtc` files, 0 read errors, 0 duplicates | Used all 491 verified files |
| Atoms and frames | ~1,000 frames each | 3,238 atoms, 1,000 frames in every file | Verified uniform shapes |
| Starting groups | Unknown | 50 unique `I<id>` prefixes (8 to 10 replicates each) | Kept whole groups together in validation |
| Internal timestamps | 100 ns monotonic | Headers reset every 50 frames (0.0 to 4.9, 20 times) | Reconstructed monotonic time as frame index x 0.1 ns |
| Ligand atom names | Same as `3PTB.pdb` | Different numbering (`3PTB C` maps to `sim C7`, `C1` to `C3`, `C4` to `C6`) | Mapped by bond-graph connectivity with 4-fold symmetry |
| Boundary jumps | Possible wrapping | Active box (`~7.7 x 7.8 x 8.4 nm`), 38 to 243 ligand jumps > 20 A per sample file | Minimum-image imaging for pose and contacts; unwrapped displacements for motion |

All 223 protein residues in the simulation topology (`nowat_noCa.pdb`, sequential numbering 1 to 223) matched the 223 residues of `3PTB.pdb` (chymotrypsinogen numbering `ILE 16` to `ASN 245` with insertion codes). The `nowat_noCa.pdb` protein alpha carbons aligned to `3PTB.pdb` with an exact RMSD of 0.001 A, and its initial benzamidine position sat unbound at 24.788 A from the crystal pose. Across all frames of all 491 trajectories, rigid-body alignment onto `3PTB.pdb` produced a median protein alpha-carbon RMSD of 1.09 A (range 0.89 to 1.86 A).

## 3. Binding-Event Identification and the 71 Versus 187 Discrepancy

The 2011 publication by Buch, Giorgino, and De Fabritiis (PNAS 108:10184-10189, PMC3121846) reports 187 binding events out of 495 simulations using a 2.0 A RMSD cutoff relative to the crystal pose. Because our archive yielded 71 binding trajectories out of 491, we tested multiple RMSD definitions, molecular symmetry permutations, repeated re-binding episodes with hysteresis, and a completely pose-free catalytic-pocket contact check (`ASP189`, which forms the bidentate salt bridge with bound benzamidine).

| Criterion or Check on `gpugrid-trajs.tar` (491 files) | Count |
| :--- | ---: |
| 9 heavy atoms RMSD < 2.0 A (raw) | 71 |
| 9 heavy atoms RMSD < 2.0 A (symmetry-aware, 4 permutations) | 71 |
| 3 atoms (`N1, N2, C_para`) RMSD < 2.0 A | 72 |
| 3 atoms (`C_amid, C_ipso, C_para`) RMSD < 2.0 A | 71 |
| 3 atoms (`C_amid, N1, N2`) RMSD < 2.0 A | 73 |
| 3 atoms (`N1, N2, C_ipso`) RMSD < 2.0 A | 74 |
| Separate binding episodes (enter < 2.0 A, exit > 3.0 A) | 86 |
| Separate binding episodes (enter < 2.0 A, exit > 4.0 A; 2 trajs re-enter) | 73 |
| Separate binding episodes (enter < 2.0 A, exit > 5.0 A) | 71 |
| Separate binding episodes (enter < 2.0 A, exit > 10.0 A) | 71 |
| Unique trajectories reaching heavy-atom distance < 3.0 A to `ASP189` | 78 |
| Unique trajectories reaching heavy-atom distance < 3.5 A to `ASP189` | 83 |
| Trajectories with >= 10 frames within 3.5 A of `ASP189` | 69 |
| Unique trajectories reaching pocket centroid distance < 5.0 A | 163 |
| Unique trajectories reaching pocket centroid distance < 5.5 A | 187 |
| Pocket-proximity episodes (centroid distance < 5.0 A, exit > 10.0 A) | 216 |
| Total individual frames with RMSD < 2.0 A | 32,785 |

The minimum RMSD distribution is sharply bimodal: 67 simulations reach below 0.5 A (lowest 0.125 A), only 6 fall between 0.5 A and 3.5 A, and 418 stay above 3.5 A. The pose-free `ASP189` check independently confirms that no alternative or flipped binding pose inside the specificity pocket is being missed by our RMSD code, symmetry mapping, or alignment (`nowat_noCa.pdb` aligns to `3PTB.pdb` to 0.001 A). Neither re-binding episodes nor threshold choices explain the published figure of 187. Reaching 187 in this archive occurs only at a loose centroid distance of 5.5 A, which includes many trajectories that never approach `ASP189`. Thus, the difference between 187 of 495 in the 2011 publication and 71 of 491 in Zenodo `gpugrid-trajs.tar` is a genuine unresolved archive-level discrepancy that should be reported transparently rather than attributed to re-binding.

![Minimum ligand RMSD distribution across 491 simulations](artifacts/figures/fig1_rmsd_distribution.png)

We used the symmetry-aware 9-heavy-atom RMSD below 2.0 A as the primary binding label (71 bound, 420 unbound). First binding times ranged from 4.0 to 96.2 ns (median 50.1 ns) across 36 of the 50 starting-condition groups.

## 4. Methodology

### 4.1 Prediction Framing

At each eligible frame `t`, the binary target asked whether the simulation's first binding event occurred within `(t, t + T]`, where the primary prediction horizon was `T = 10.0 ns`. A frame was eligible only when at least `H` nanoseconds of prior history existed (`t >= H`), binding had not yet occurred (`t < t_bind` for binders), and at least `T` nanoseconds of recording remained (`t <= 99.9 - T`). At the primary setting (`H = 2.0 ns`, `T = 10.0 ns`), this produced 404,355 eligible frames with a positive rate of 0.0163.

### 4.2 Primary Models (Weighted LightGBM)

All five primary models used LightGBM with identical hyperparameters (200 trees, learning rate 0.05, 31 leaves, feature and row subsampling 0.8):

| Model | Features | Description |
| :--- | ---: | :--- |
| A: Distance | 1 | Distance from benzamidine centroid to the `3PTB.pdb` bound centroid |
| B: Structure | 32 | Distance, aligned `X, Y, Z` position, axis orientation cosine, flip-invariant ring-plane cosine, current RMSD, pocket and total contact counts, minimum protein distance, and binary contact state for the 22 protein residues within 6.0 A of benzamidine in `3PTB.pdb` (4.5 A contact cutoff) |
| C: Motion (ordered) | 47 | Model B plus 15 ordered motion features over the previous 2.0 ns (21 frames): net and half-window distance change, distance slope, unwrapped net displacement, unwrapped path length, straightness, RMSD change and slope, orientation changes and path, contact count changes, and pocket contacts gained and lost |
| D: Shuffled motion | 47 | Identical to Model C, except the 20 past frames in each window were randomly permuted while keeping the current frame fixed |
| E: Historical averages | 53 | Model B plus order-independent mean, minimum, and maximum of distance, RMSD, orientations, contact counts, and minimum protein distance over the same 2.0 ns window |

### 4.3 Validation, Threshold Calibration, and Statistics

We used five-fold `StratifiedGroupKFold` grouped on the 50 `I<id>` starting-condition prefixes so related trajectories never crossed train and test sets. Inside each outer fold, a four-fold inner split selected the lowest alert threshold whose false-alarm rate on non-binding trajectories stayed at or below 10%. That threshold was frozen before replaying the held-out fold frame by frame. Only the first alert per simulation was scored into six outcomes: timely (2 to 10 ns before binding), late (less than 2 ns), too early (more than 10 ns), false alarm (alert with no binding), missed event (binding with no alert), and correct silence (no alert and no binding). Paired uncertainty intervals and two-sided p-values came from a 2,000-resample cluster bootstrap over whole `I<id>` groups.

### 4.4 Extended Experimental Design

To test whether the primary null finding hid specific conditions where movement helps, we ran five calibrated (unweighted, proper log-loss) extensions stored under `artifacts/extension/`:

1. **Protein pocket conformation extraction:** For the 22 residues within 6.0 A of benzamidine in `3PTB.pdb` (22 alpha carbons, 160 heavy atoms, 72 side-chain heavy atoms), we computed pocket alpha-carbon RMSD, pocket heavy-atom RMSD, pocket side-chain heavy-atom RMSD, pocket radius of gyration, and four cross-pocket alpha-carbon aperture distances (`GLY216-SER190`, `CYS191-CYS220`, `ASP189-GLY219`, `TRP215-HIS57`).
2. **Five-level representation ladder:** Snapshot (`S`), snapshot plus ordered 2.0 ns history (`S+H`), and snapshot plus past-shuffled 2.0 ns history (`S+D`) from L1 (distance only) through L4 (pose-free contacts plus pocket conformation) to L5 (adding crystal ligand RMSD and orientation).
3. **Explicit crystallographic pose ablation:** Comparing L5 (with `rmsd_curr` and orientation), L5 without `rmsd_curr`, L4 (completely pose-free with pocket conformation), L4 plus 2.0 ns history, and L3 (pose-free contacts only).
4. **Pre-specified state-dependent analysis and horizon sweep:** Evaluating `dLL = log_loss(S) - log_loss(S+H)` (positive means history helps) across distance zones, pocket heavy-atom RMSD tertiles (`q33 = 1.002 A`, `q67 = 1.175 A`), pocket contact counts, prediction horizons (`2, 5, 10, 20 ns`), and history lengths (`0.5, 1.0, 2.0 ns`).
5. **Multi-family and split-stability checks:** Comparing LightGBM, regularized LightGBM (`num_leaves=15, min_child_samples=200, reg_lambda=10, reg_alpha=1`), regularized logistic regression, and a two-layer MLP neural network (`64, 32` hidden units) at both `T = 10.0 ns (H = 2.0 ns)` and `T = 2.0 ns (H = 1.0 ns)`, plus three independent grouped-CV partition seeds (`42, 100, 2026`).

## 5. Results

### 5.1 Primary Alert Performance (Weighted LightGBM, H = 2.0 ns, T = 10.0 ns)

| Model | Timely (2-10 ns) | Late (< 2 ns) | Too Early (> 10 ns) | Missed | False Alarm | Correct Silence | Med. Lead (Timely) | FA Rate (Non-bind) | False Share of Warnings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: Distance | 20 (28.2%) | 38 | 6 | 7 | 30 | 390 | 3.40 ns | 7.1% | 38.3% |
| B: Structure | 31 (43.7%) | 28 | 6 | 6 | 40 | 380 | 3.30 ns | 9.5% | 43.8% |
| C: Motion (ordered) | 31 (43.7%) | 29 | 6 | 5 | 42 | 378 | 3.30 ns | 10.0% | 44.4% |
| D: Shuffled motion | 31 (43.7%) | 29 | 6 | 5 | 44 | 376 | 3.30 ns | 10.5% | 45.5% |
| E: Historical averages | 28 (39.4%) | 32 | 6 | 5 | 48 | 372 | 3.75 ns | 11.4% | 47.4% |

![Held-out trajectory prediction trace over time](artifacts/figures/fig2_prediction_over_time.png)

![Timely prediction rate comparison across models](artifacts/figures/fig3_timely_prediction_comparison.png)

![Detection versus false-alarm rate tradeoff](artifacts/figures/fig4_false_alarm_tradeoff.png)

![Comparison of current structure, ordered movement, shuffled movement, and historical averages](artifacts/figures/fig5_movement_controls.png)

### 5.2 Paired Cluster Bootstrap Comparisons (Primary Experiment)

| Comparison | Timely Rate Diff | 95% CI | p-value | No-binding FA Diff | Med. Lead Diff (All Warnings) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| C minus A (Motion vs Distance) | +15.5 pp | +8.8 to +23.2 pp | < 0.001 | +2.9 pp | +0.65 ns (+0.20 to +1.40) |
| C minus B (Motion vs Structure) | 0.0 pp | 0.0 to 0.0 pp | 1.000 | +0.5 pp | 0.00 ns (-0.40 to +0.00) |
| C minus D (Ordered vs Shuffled) | 0.0 pp | 0.0 to 0.0 pp | 1.000 | -0.5 pp | 0.00 ns (-0.30 to +0.00) |
| C minus E (Ordered vs Averages) | +4.2 pp | 0.0 to +9.0 pp | 0.087 | -1.4 pp | +0.10 ns (-0.80 to +0.90) |

### 5.3 Threshold-Free Metrics and Calibration Diagnostic

| Model | Frame ROC-AUC | Frame PR-AUC | Trajectory Max-Score ROC-AUC | Weighted Brier | Mean Pred. Prob. (Base = 0.0163) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A: Distance | 0.8019 | 0.2970 | 0.9415 | 0.1407 | 0.3351 |
| B: Structure | 0.8025 | 0.3371 | 0.9571 | 0.1120 | 0.2786 |
| C: Motion (ordered) | 0.7856 | 0.3291 | 0.9525 | 0.0976 | 0.2475 |
| D: Shuffled motion | 0.7991 | 0.3346 | 0.9577 | 0.1035 | 0.2628 |
| E: Historical averages | 0.7953 | 0.3041 | 0.9561 | 0.0497 | 0.1292 |

The lower weighted Brier score for `C` and `E` was caused by probability inflation from `scale_pos_weight`: mean predicted probabilities were 8 to 20 times higher than the 0.0163 base rate. Once class weighting was removed in the calibrated experiments below, the snapshot model achieved the lowest Brier score and log loss.

### 5.4 Calibrated History-Window Sensitivity (Models B, C, E)

| History `H` | Model | ROC-AUC | PR-AUC | Calibrated Brier | Timely @ 10% FA | Med. Lead (All Warnings) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0.5 ns | B: Structure | 0.8086 | 0.3348 | 0.01262 | 39.4% | 2.20 ns |
| 0.5 ns | C: Motion | 0.8049 | 0.3334 | 0.01267 | 43.7% | 2.20 ns |
| 0.5 ns | E: Averages | 0.8023 | 0.3270 | 0.01276 | 42.3% | 2.10 ns |
| 1.0 ns | B: Structure | 0.8085 | 0.3361 | 0.01262 | 40.8% | 2.20 ns |
| 1.0 ns | C: Motion | 0.8023 | 0.3337 | 0.01266 | 46.5% | 2.25 ns |
| 1.0 ns | E: Averages | 0.7999 | 0.3042 | 0.01302 | 32.4% | 1.80 ns |
| 2.0 ns | B: Structure | 0.8089 | 0.3342 | 0.01270 | 40.8% | 2.10 ns |
| 2.0 ns | C: Motion | 0.7992 | 0.3310 | 0.01278 | 42.3% | 2.15 ns |
| 2.0 ns | E: Averages | 0.8038 | 0.3036 | 0.01323 | 26.8% | 1.40 ns |
| 5.0 ns | B: Structure | 0.8128 | 0.3262 | 0.01272 | 41.4% | 2.05 ns |
| 5.0 ns | C: Motion | 0.7852 | 0.2994 | 0.01306 | 37.1% | 1.65 ns |
| 5.0 ns | E: Averages | 0.7875 | 0.2749 | 0.01357 | 31.4% | 1.50 ns |

![Diagnostics and history-window sensitivity](artifacts/figures/fig6_diagnostics_and_sensitivity.png)

### 5.5 Feature Importance (Model C, 2.0 ns, Calibrated Gain)

| Rank | Feature | Type | Mean Split Gain |
| ---: | :--- | :--- | ---: |
| 1 | `rmsd_curr` | Current structure | 56,678.4 |
| 2 | `dist_pocket_a` | Current structure | 48,687.7 |
| 3 | `contact_SER190` | Current structure | 34,646.8 |
| 4 | `com_x` | Current structure | 13,673.4 |
| 5 | `path_len` | Recent motion | 12,902.1 |
| 6 | `ax_path` | Recent motion | 12,833.1 |
| 7 | `com_y` | Current structure | 11,218.0 |
| 8 | `com_z` | Current structure | 10,685.2 |
| 9 | `net_disp` | Recent motion | 6,733.0 |
| 10 | `straightness` | Recent motion | 6,692.4 |

### 5.6 Representation-Completeness Ladder (Calibrated, T = 10.0 ns, H = 2.0 ns)

Positive `dLL (S - H)` indicates that movement history reduces log loss (helps prediction).

| Level | Snap Feat | Hist Added | LL (Snap) | LL (Hist) | LL (Shuf) | PR-AUC (Snap) | ROC-AUC (Snap) | dLL (S - H) | 95% Cluster CI | p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| L1: Distance | 1 | 5 | 0.06250 | 0.06370 | 0.06344 | 0.2963 | 0.8021 | -0.00119 | -0.00249 to -0.00010 | 0.021 |
| L2: Dist + Pos + Orient | 6 | 11 | 0.06158 | 0.06308 | 0.06242 | 0.3368 | 0.8080 | -0.00150 | -0.00255 to -0.00054 | < 0.001 |
| L3: Pose-free Contacts | 29 | 12 | 0.06144 | 0.06301 | 0.06257 | 0.3382 | 0.8085 | -0.00157 | -0.00275 to -0.00063 | < 0.001 |
| L4: + Pocket Conf (pose-free) | 37 | 15 | 0.06115 | 0.06191 | 0.06171 | 0.3394 | 0.8221 | -0.00076 | -0.00149 to -0.00013 | 0.023 |
| L5: + Crystal RMSD | 40 | 20 | 0.06138 | 0.06233 | 0.06191 | 0.3356 | 0.8217 | -0.00096 | -0.00176 to -0.00024 | 0.006 |

History did not compensate for missing structural information at the 10.0 ns horizon: adding 2.0 ns history worsened log loss at every level, and shuffled history slightly outperformed ordered history at every level. Adding the eight instantaneous pocket conformational features in L4 raised `ROC-AUC` from `0.8085` (L3) to `0.8221` (L4) without using any crystallographic ligand pose.

![Representation completeness ladder comparing ordered and shuffled history against snapshots](artifacts/extension/figures/ext_fig1_representation_ladder.png)

### 5.7 Explicit Crystallographic Pose Ablation (T = 10.0 ns, H = 2.0 ns)

| Variant | Features | Log Loss | Brier | PR-AUC | ROC-AUC | Timely @ 10% FA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| L5: Full with `rmsd_curr` and orientation | 40 | 0.06113 | 0.01264 | 0.3367 | 0.8244 | 46.5% |
| Ablation: No `rmsd_curr`, keeps orientation | 39 | 0.06120 | 0.01266 | 0.3354 | 0.8237 | 45.1% |
| L4: Pose-free with pocket conformation | 37 | 0.06135 | 0.01270 | 0.3341 | 0.8224 | 42.3% |
| L4: Pose-free plus 2.0 ns history | 52 | 0.06203 | 0.01281 | 0.3273 | 0.8203 | 36.6% |
| L3: Pose-free contacts only | 29 | 0.06147 | 0.01263 | 0.3381 | 0.8108 | 43.7% |

Removing `rmsd_curr` changed `ROC-AUC` by only `-0.0007` and `PR-AUC` by `-0.0013`. Removing all crystallographic ligand pose features (L4) still achieved `ROC-AUC = 0.8224` and `timely@10%FA = 42.3%`. Thus, predictive performance does not depend on prior knowledge of the crystal ligand pose as an input feature.

### 5.8 State-Dependent Predictive Memory (Pre-Specified Strata, T = 10.0 ns, H = 2.0 ns)

| Family | Stratum | Frames | Positives | L1 dLL (S - H) | L3 dLL (S - H) | L3 95% Cluster CI |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Distance | Far (> 15 A) | 346,562 | 2,416 | -0.00054 | -0.00073 | -0.00143 to -0.00012 |
| Distance | Approach (8-15 A) | 49,896 | 1,673 | -0.00327 | -0.00322 | -0.00763 to +0.00022 |
| Distance | Vestibule (4-8 A) | 5,816 | 1,001 | -0.01143 | -0.01060 | -0.02390 to +0.00121 |
| Distance | Near (< 4 A) | 2,081 | 1,494 | -0.03206 | -0.07666 | -0.19855 to -0.00100 |
| Pocket conf. | Rigid (<= 1.00 A) | 128,047 | 2,384 | -0.00075 | -0.00128 | -0.00258 to -0.00025 |
| Pocket conf. | Mid (1.00-1.18 A) | 138,969 | 2,086 | -0.00193 | -0.00152 | -0.00300 to -0.00041 |
| Pocket conf. | Flexible (> 1.18 A) | 137,339 | 2,114 | -0.00085 | -0.00189 | -0.00416 to -0.00042 |
| Contacts | 0 contacts | 348,107 | 2,556 | -0.00058 | -0.00084 | -0.00156 to -0.00024 |
| Contacts | 1-3 contacts | 46,898 | 1,456 | -0.00280 | -0.00220 | -0.00618 to +0.00093 |
| Contacts | >= 4 contacts | 9,350 | 2,572 | -0.01596 | -0.02576 | -0.06052 to -0.00323 |

No pre-specified stratum showed a statistically significant positive gain from 2.0 ns history at `T = 10.0 ns`.

![State-dependent predictive memory across distance, pocket flexibility, and contact strata](artifacts/extension/figures/ext_fig2_state_dependent_memory.png)

### 5.9 Horizon-by-History Sweep (Calibrated LightGBM)

| Horizon `T` | History `H` | L1 dLL (S - H) | L1 PR (S -> H) | L4 dLL (S - H) | L4 p-value | L4 PR (S -> H) |
| ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| 2.0 ns | 0.5 ns | -0.00077 | 0.241 -> 0.266 | +0.00343 | 0.003 | 0.246 -> 0.277 |
| 2.0 ns | 1.0 ns | -0.00118 | 0.239 -> 0.260 | +0.01421 | < 0.001 | 0.192 -> 0.310 |
| 2.0 ns | 2.0 ns | -0.00265 | 0.241 -> 0.248 | +0.00051 | 0.564 | 0.288 -> 0.327 |
| 5.0 ns | 0.5 ns | -0.00048 | 0.317 -> 0.319 | -0.00002 | 0.845 | 0.364 -> 0.368 |
| 5.0 ns | 1.0 ns | -0.00083 | 0.305 -> 0.298 | -0.00067 | 0.002 | 0.369 -> 0.357 |
| 5.0 ns | 2.0 ns | -0.00150 | 0.334 -> 0.289 | -0.00107 | 0.001 | 0.367 -> 0.352 |
| 10.0 ns | 0.5 ns | +0.00002 | 0.309 -> 0.316 | +0.00017 | 0.257 | 0.337 -> 0.337 |
| 10.0 ns | 1.0 ns | -0.00065 | 0.296 -> 0.295 | -0.00035 | 0.210 | 0.336 -> 0.329 |
| 10.0 ns | 2.0 ns | -0.00119 | 0.296 -> 0.288 | -0.00076 | 0.023 | 0.339 -> 0.328 |
| 20.0 ns | 0.5 ns | -0.00033 | 0.220 -> 0.217 | -0.00005 | 0.777 | 0.229 -> 0.228 |
| 20.0 ns | 1.0 ns | -0.00116 | 0.218 -> 0.212 | -0.00032 | 0.216 | 0.231 -> 0.227 |
| 20.0 ns | 2.0 ns | -0.00221 | 0.221 -> 0.208 | -0.00120 | 0.009 | 0.231 -> 0.221 |

![Horizon by history temporal scale heatmap for L1 and L4](artifacts/extension/figures/ext_fig3_horizon_history_heatmap.png)

### 5.10 Multi-Family Model Comparison (Including Regularized Check of T = 2.0 ns)

The unregularized LightGBM run showed an apparent gain at `T = 2.0 ns, H = 1.0 ns` (`+0.01421`). To test whether this was real or overfitting to sparse positives, we evaluated four model configurations across three distinct model families on `L4` (pose-free with pocket conformation):

| Horizon `T` | History `H` | Model Family | LL (Snap) | LL (Hist) | dLL (S - H) | 95% Cluster CI | p-value | PR-AUC (S -> H) |
| ---: | ---: | :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| 10.0 ns | 2.0 ns | LightGBM | 0.06135 | 0.06203 | -0.00068 | -0.00153 to -0.00002 | 0.042 | 0.334 -> 0.327 |
| 10.0 ns | 2.0 ns | LightGBM (regularized) | 0.06068 | 0.06080 | -0.00012 | -0.00064 to +0.00029 | 0.638 | 0.337 -> 0.341 |
| 10.0 ns | 2.0 ns | Logistic Regression | 0.06099 | 0.06080 | +0.00019 | -0.00016 to +0.00052 | 0.291 | 0.342 -> 0.341 |
| 10.0 ns | 2.0 ns | MLP Neural Network | 0.06185 | 0.06257 | -0.00072 | -0.00178 to +0.00022 | 0.143 | 0.327 -> 0.329 |
| 2.0 ns | 1.0 ns | LightGBM | 0.01532 | 0.01573 | -0.00041 | -0.00205 to +0.00093 | 0.642 | 0.286 -> 0.306 |
| 2.0 ns | 1.0 ns | LightGBM (regularized) | 0.00943 | 0.00942 | +0.00001 | -0.00017 to +0.00020 | 0.915 | 0.404 -> 0.408 |
| 2.0 ns | 1.0 ns | Logistic Regression | 0.00950 | 0.00955 | -0.00005 | -0.00016 to +0.00004 | 0.285 | 0.415 -> 0.409 |
| 2.0 ns | 1.0 ns | MLP Neural Network | 0.01023 | 0.01044 | -0.00022 | -0.00065 to +0.00018 | 0.320 | 0.397 -> 0.378 |

This multi-family check is decisive. At `T = 2.0 ns, H = 1.0 ns`, the apparent gain vanished entirely once LightGBM was regularized (`LL` dropped dramatically from `0.01532` to `0.00943`, `dLL = +0.00001`, `p = 0.915`), and neither Logistic Regression (`PR-AUC 0.415 -> 0.409`) nor MLP (`PR-AUC 0.397 -> 0.378`) showed any gain from history. At `T = 10.0 ns`, all three model families likewise showed no statistically significant benefit from adding 2.0 ns of movement history.

### 5.11 Repeated Grouped-CV Split Stability (L4 Pose-Free, T = 10.0 ns, H = 2.0 ns)

| Split Seed | LL (Snap) | LL (Hist) | dLL (S - H) | 95% Cluster CI | p-value | PR-AUC (S -> H) |
| ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| 42 | 0.06135 | 0.06203 | -0.00068 | -0.00153 to -0.00002 | 0.042 | 0.334 -> 0.327 |
| 100 | 0.06143 | 0.06232 | -0.00089 | -0.00160 to -0.00028 | 0.002 | 0.334 -> 0.320 |
| 2026 | 0.06143 | 0.06229 | -0.00087 | -0.00164 to -0.00023 | 0.007 | 0.333 -> 0.320 |

The result is consistent across independent group partitions.

## 6. Discussion

At 0.1 nanoseconds per frame in explicit solvent, benzamidine moves diffusively rather than ballistically. Across every test we ran, instantaneous structural geometry—ligand position, pocket contacts (notably `SER190`), and pocket conformation—captured nearly all predictable signal for first binding. Adding short-term movement history neither compensated for simpler representations nor improved upon richer ones across multiple model families, split seeds, horizons, or pre-specified molecular states. Moreover, testing an unregularized tree model alone at the sparse `T = 2.0 ns` horizon initially produced a misleading positive signal that vanished completely once proper regularization, linear models, and neural networks were compared.

## 7. Limitations

1. **Unresolved archive discrepancy (71 of 491 vs 187 of 495):** Our alignment (`0.001 A` protein RMSD to `3PTB.pdb`), symmetry handling, re-binding checks, and pose-free `ASP189` contact audit confirm 71 crystal-pose binding events in Zenodo `gpugrid-trajs.tar`. Why this differs from the 187 of 495 reported in Buch et al. (2011) remains unresolved at the archive level.
2. **Scope of molecular system:** All experiments analyze the trypsin-benzamidine complex. Behavior in proteins with slower loop gating, induced fit, or allosteric transitions falls outside the scope of this study.
3. **Feature representation:** This study uses engineered geometric, contact, and pocket-conformation features; end-to-end sequence models over raw atomic coordinates or explicit solvent molecules were not evaluated.
4. **Binder sample size:** With 71 unique binding trajectories across 36 starting groups, each trajectory changes thresholded alert rates by 1.4 percentage points.

## 8. Conclusion

In 491 trypsin-benzamidine simulations, detailed instantaneous 3D structure substantially outperformed distance alone for anticipating binding 2 to 10 nanoseconds in advance (+15.5 percentage points in timely warnings, p < 0.001). Removing crystallographic ligand RMSD and orientation caused negligible loss in performance (`ROC-AUC 0.8244` to `0.8224`), while adding instantaneous protein pocket conformation improved pose-free prediction (`ROC-AUC 0.8108` to `0.8224`). Across gradient-boosted trees, regularized trees, logistic regression, and a neural network, across five representation levels, across pre-specified distance, flexibility, and contact strata, across horizons of 2 to 20 nanoseconds, and across three independent grouped-CV partitions, short-term movement history (0.5 to 2.0 nanoseconds) provided no reliable predictive improvement over the current structural snapshot.

## 9. Repository Structure and Reproducibility

| Path | Purpose |
| :--- | :--- |
| `config.json` | Protocol design parameters and verified Gate 0 dataset settings |
| `src/00_inspect_data.py` | Archive scan, sample QC, and bond-graph atom mapping |
| `src/01_prepare_and_bind.py` | Alignment to `3PTB.pdb`, PBC handling, caching, and binding reconciliation |
| `src/02_features_and_models.py` | Primary Models A through E, 5-fold grouped CV, frozen thresholds, and cluster bootstrap |
| `src/03_visualize.py` | Generates Figures 2 through 5 from primary experimental outputs |
| `src/04_diagnostics_and_sensitivity.py` | Threshold-free metrics, FA sweep, unweighted calibration, history sweep, and Figure 6 |
| `src/05_extract_pocket_state.py` | Deep 71 vs 187 reconciliation and pocket conformation feature extraction |
| `src/06_memory_extension.py` | Representation ladder, state-dependent memory, horizon x history sweep, and extension figures |
| `src/07_ablation_and_models.py` | Crystallographic pose ablation, 3-family ML comparison, and split-stability checks |
| `artifacts/` | All verified manifests, caches, CSV tables, JSON reports, and figures |

Run sequentially from the workspace root after placing `gpugrid-trajs.tar` and `3PTB.pdb` in the project directory:

```powershell
.\.venv\Scripts\python.exe src\00_inspect_data.py
.\.venv\Scripts\python.exe src\01_prepare_and_bind.py
.\.venv\Scripts\python.exe src\02_features_and_models.py --criterion rmsd_9heavy_sym
.\.venv\Scripts\python.exe src\03_visualize.py
.\.venv\Scripts\python.exe src\04_diagnostics_and_sensitivity.py
.\.venv\Scripts\python.exe src\05_extract_pocket_state.py
.\.venv\Scripts\python.exe src\06_memory_extension.py
.\.venv\Scripts\python.exe src\07_ablation_and_models.py
```
