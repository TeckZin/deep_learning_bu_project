# Next steps: loss alignment (track L) and per-step improvement (track K)

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Status: proposal 2026-11-29; B0 round results added 2026-12-01 (see "B0 round"); loop round 1 (K3, K5, K7) finished
2026-12-03 (see "Loop round 1"). **Best recipe is still K2b (score 59.74).** Loss routing is tabled. Two priorities:
1. **Loss aligned with the goal:** the best validation model with sensible output (no exploits such as clDice pinholes).
2. **Each step K should improve on the last.**

Fold 0, 40 epochs, attempt11 recipe unless stated. Status tags: **[done]**, **[running]**, **[planned]**, **[idea]**.
Related: `cldice_pinholes.md`, `attempt10_patch_seams.md`, `../Papers/pointrend_cascadepsp_notes.md`.

## What we know

**Scoring** (handout):
- Score = 0.2 Q(K1) + 0.2 Q(K2) + 0.4 Q(K4) + 0.2 Q(stress, K4).
- Q = 0.5 IoU + 0.3 clDice + 0.2 BIoU.
- K1 alone is 20% of the score, and "deliberately weakening an early prediction" earns nothing. Making later steps
  matter must not cost K1.
- Our default step weights (1, 1, 1, 2, normalized) already roughly match the score's K weights.

**Later steps are idle.**
- Runs with the full loss: K1 -> K4 between -0.04 and +0.32.
- attempt11 training loss: y0 0.55 -> y1 0.399 -> y2 0.392 -> y3 0.391 -> y4 0.391. Step 1 does all the work.
- Why: every step sees the same image, features and resolution, and the core attends globally, so one step
  already has all the information. Under an absolute per-step loss, the best strategy is to solve everything at
  step 1 and then hold.
- Iteration can only help if (a) one step can't do everything, (b) each step reads something new that depends on
  y_t, or (c) training rewards improvement or shows later steps states they must fix.

**Loss and iteration are linked.**
- BCE-only (`-bce`, 2 seeds) iterates: K1 -> K4 +1.38 / +0.60, but K1 is lower (58.0 / 57.6 vs about 59.8).
- About a third of that is calibration drift (`calib.py`, seed 0). BCE-only under-predicts road at step 1 (area
  ratio 0.86), and steps 2-4 grow the roads outward (0.90 at K4). At each K's best threshold, K1 -> K4 is about
  +0.9, not +1.4.
- Hypothesis: Dice and clDice are batch-level losses that saturate after one good step, while per-pixel BCE keeps
  sending gradient to the remaining wrong pixels.
- **[done]** Confirmed by the loss ladder and Dice sweep below: Dice idles later steps.

**BIoU has the most headroom** (13-15; H0 10). **[done]** `calib.py` (scratch `code/fdzeolla/diag/` on the SCC)
on attempt10, attempt11 and attempt11-bce, fold 0:
- Dice/clDice runs: the 0.5 threshold is fine. Quality is flat between t = 0.45 and 0.6 (best gain +0.03).
- BCE-only is under-confident. Best threshold is about 0.40-0.45: K1 58.01 -> 58.73 (+0.72), K4 59.40 -> 59.66
  (+0.26). It predicts too little road (area 0.86-0.90, false positives 0.12-0.13 of true area) and misses 59-62% of
  near-edge road pixels. Any BCE-heavy loss needs a calibration check (pos_weight or a learned logit bias).
- True roads are about 39 px wide at the skeleton, so the BIoU band (3 px per side) is a thin strip.
- Edge errors are large. In hole-filled K4 masks, about 30% of predicted boundary pixels are 8 px or more
  outside the true road.
- About half of road pixels within 2 px of a true edge are missed (attempt11 0.50, attempt10 0.46,
  BCE-only 0.59), vs 0.16-0.20 in road interiors.
- On covered roads, predictions are about 2 px too narrow per side. Area still matches (ratio 1.01-1.05) because
  about 85% of false positives land on "background"-class land.
- A lower threshold doesn't fix the narrowing: edges are uncertain, not shifted. H0 shows the same pattern (miss
  rate at edges 0.54), so it's largely inherited.
- In the Dice/clDice runs, steps 2-4 change none of this (width, offsets and edge misses are the same at K1, K2,
  K4). In BCE-only they grow under-predicted roads outward (see above).
- Caveats: the width estimator reads about 1 px low on both predicted and true roads, so the comparison holds
  but absolute widths are slightly low. Part of the edge disagreement may be label noise.

**Stress augmentation is off.** `stress_aug: 0` in the attempt10/11 recipes, although stress K4 is 20% of the score.

**clDice pinholes** (`cldice_pinholes.md`): soft clDice teaches 1-px holes that raise clDice and cut BIoU. The
holes are worth about +0.7 quality under the official score. The TA advises against a strong clDice term.

## Baseline B0

- attempt11 architecture plus the better of the full loss and R2 (`--cldice-weight 0`), compared on
  **hole-filled** quality.
- **[done]** Chosen 2026-11-30: BCE edge x4 + dice 0.25, no clDice (see the loss ladder).

**Every run reports:**
- the score proxy (0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4) and quality at K1/K2/K4;
- per-step gains K0->K1, K1->K2, K2->K4 (quality and each of IoU, clDice, BIoU), next to the same gains for
  earlier runs (B0, K2b, the caps, BCE-only, attempt10);
- K4 - K1;
- per-step train loss ratio y4/y1;
- fraction of pixels flipped per step;
- hole count (`seams.py`);
- hole-filled clDice;
- K6/K8 for later-step degradation.

Screening: 2 seeds. Seed spread is 0.2-1.2, so a single run can't separate effects under about 1 point.

## Loss ladder (L-a)

All runs use `seg_loss` = BCE (edge-weighted) + Dice + clDice; soft IoU/BIoU weights have been 0 everywhere.

| Rung | Loss | Runs | Status |
|---|---|---|---|
| R0 | BCE | `attempt11-bce` / `-bce-s1` | **[done]** 59.40 / 58.21 (K4) |
| R1 | BCE + Dice | `attempt11-dice` / `-dice-s1` | **[done]** 58.22 / 58.09; K1->K4 -0.04 / -0.02; 2,230 / 527 holes |
| R2 | BCE edge x4 + Dice (full minus clDice) | `attempt11-nocl` / `-nocl-s1` | **[done]** 58.97 / 59.09; K1->K4 +0.06 / -0.03; 611 / 951 holes |
| R3 | BCE edge x4 + Dice + 0.2 clDice | `attempt11` / `-s1` | **[done]** 60.06 / 59.85; 59.61 hole-filled (seed 0); 124k holes |
| Dice sweep | BCE edge x4 + dice_weight 0 / 0.25 / 0.5 (no clDice; dice 1 = R2) | `attempt11-d0`, `-d025`, `-d05` (+ `-s1`) | **[done]** K4 58.69 / 58.84, **59.65 / 59.60**, 59.49 / 59.29 |

- R2 vs R3 isolates clDice: does it add anything on hole-filled quality?
- R2 also tests whether BCE's better iteration comes from dropping clDice or from dropping Dice and the edge weight.
Results (K4 at t = 0.5; `seams.py` hole counts; `calib.py`):
- R1 and R2 are calibrated at 0.5 (best threshold gains <= 0.04); hole-filling changes nothing.
- **Without clDice the pinholes are gone** (hundreds to about 2k holes, near the labels' 582).
- **Dice idles later steps:** R1 and R2 are flat across K in all four seeds. BCE alone iterates (partly calibration drift).
- **Edge x4 helps:** R2 vs R1 about +0.9, with higher BIoU.
- **clDice's real benefit is about +0.6** (R3 hole-filled 59.61 vs R2 about 59.0), from connectivity (filled clDice 76.6 vs
  75.6-75.8). One seed only.
- R3 seed 1 hole-filled: 59.15, so **clDice's real benefit over R2 is about +0.35** (2-seed hole-filled means 59.38 vs 59.03).
- **Dice sweep** (edge x4, no clDice; best checkpoints, K4 at t = 0.5, 2 seeds):
  - dice 0: 58.69 / 58.84, K1->K4 +1.00 / +0.54, slightly under-confident (area 0.89-0.94);
  - **dice 0.25: 59.65 / 59.60**, K1->K4 +0.42 / +0.13, BIoU 16.2 / 16.3, calibrated, no pinholes;
  - dice 0.5: 59.49 / 59.29, +0.29 / +0.08;
  - dice 1 (R2): 58.97 / 59.09, +0.06 / -0.03.
  - Dice 0.25 beats the full loss once pinholes are filled (59.63 vs 59.38).
  - Mean K1->K4 falls as the Dice weight rises (+0.77, +0.28, +0.19, +0.02): Dice idles later steps.
- **B0 (decided 2026-11-30): BCE edge x4 + dice 0.25, no clDice** (`--dice-weight 0.25 --cldice-weight 0`).
  R3 stays the raw-score reference.

## B0 round (2026-11-30)

**[done]** One change from B0 each, 40 epochs, 2 seeds. Best checkpoint = epoch 40 in every run (the cosine LR
reaches its floor there, so this doesn't by itself mean the runs are undertrained). Score proxy =
0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4. Values are 2-seed means; seed spread is about +/-0.3-0.4.

| Run | Change (flags) | K1 | K4 | K4-K1 | Stress | Score | vs B0 |
|---|---|---|---|---|---|---|---|
| B0 `attempt11-d025` | `--dice-weight 0.25 --cldice-weight 0` | 59.35 | 59.63 | +0.28 | 59.08 | 59.47 | - |
| K2b `b0-k2str` | `--damage-strength 0.25,1` | 59.48 | **59.99** | +0.52 | **59.36** | **59.74** | **+0.27** |
| K1 `b0-cap4` | `--set head.dy_cap=4` | 59.24 | 59.84 | +0.60 | 59.27 | 59.58 | +0.11 |
| K1 `b0-cap2` | `--set head.dy_cap=2` | 58.64 | 59.93 | **+1.30** | 59.21 | 59.48 | +0.01 |
| gamma `b0-gamma05` | `--step-weights 0.125,0.25,0.5,1` | 59.08 | 59.54 | +0.46 | 59.12 | 59.37 | -0.10 |
| K2a `b0-k2edge` | `--offgrid-kinds` default + `dilate,erode` | 58.90 | 59.46 | +0.56 | 58.99 | 59.24 | -0.23 |
| L4 `b0-stress` | `--stress-aug 0.3` | 59.10 | 59.31 | +0.22 | 59.03 | 59.22 | -0.25 |

- **K2b is the only clear win:** both seeds beat both B0 seeds on K4 (59.94 / 60.04) and on score. K1 is unchanged.
- **The cap makes later steps work but costs K1.** Cap 2 gives the largest K1 -> K4 gain and the best BIoU
  (16.6 vs 16.2), but K1 drops 0.7, so the score is flat. Cap 4 sits between.
- **Stress augmentation didn't help**, not even on stress K4. Seed 0 was low (58.89).
- **Gamma and edge-shift damage** raise K1 -> K4 a little without raising the score.
- Raw run names are `fdzeolla-attempt11-<name>` (`-s1` for seed 1) on the SCC. `seams.py`/`calib.py` results for K2b and
  the caps are pending.

## Submission: K2b (2026-12-02)

- Bundle (SCC): `submissions/attempt11_k2b_fold0/` and `.zip` in the team space; leaderboard entry `OUT/k4/`.
- Model: `fdzeolla-attempt11-b0-k2str-s1` (seed 1), epoch 40, fold-0 OOF H0, trained on folds 1-4.
- Why seed 1: score proxy 59.77 vs 59.70 for seed 0 (attempt10 59.66). It is also the only seed that improves
  every metric at every step on fold 0 (seed 0's clDice drops at K2->K4, the check attempt10 failed twice).
- Fold 0, K1 / K2 / K4: quality 59.53 / 59.85 / 60.04; IoU 67.10 / 67.40 / 67.56;
  clDice 76.24 / 76.44 / 76.71; BIoU 15.55 / 16.08 / 16.24; stress K4 59.40.
- Built and checked by job 9065799 (`code/fdzeolla/diag/export.sh`): unzipped copy ran on 2 images and on one
  single image file, masks for K = 0, 1, 2, 4, 6, 8.
- Loop correctness (12 checks) is the minimum; the goal is clear improvement over steps. K1->K4 here is only +0.51.

## Loop round 1 (2026-12-02, finished 2026-12-03)

**[done]** On K2b, 2 seeds, epoch 40 (all best at epoch 40). Details, flip and `unc.py` diagnostics in
`loop_improvement_plan.md`. Values are 2-seed means (per seed in parentheses).

| Run | Change (flags) | K1 | K4 | K4-K1 | Stress | Score | vs K2b |
|---|---|---|---|---|---|---|---|
| K2b `b0-k2str` | reference | 59.48 | 59.99 | +0.52 | 59.36 | **59.74** | - |
| K7 `b0-k7` | `--set point.use=true` (late point head) | 59.03 | 58.79 | -0.25 (+0.02 / -0.51) | 58.21 | 58.77 (58.88 / 58.66) | -0.97 |
| K5 `b0-noharm` | `--no-harm-weight 2` | 58.67 | 58.69 | +0.02 | 58.08 | 58.57 (58.71 / 58.42) | -1.17 |
| K3 `b0-k3` | `--nograd-steps 4` (prob 0.5) | 57.93 | 58.08 | +0.16 (+0.31 / 0.00) | 57.49 | 57.96 (57.55 / 58.36) | -1.78 |

- **All three lose to K2b by about 1-1.8 points, and none improves K4 - K1.**
- K3: K1 -1.6, train loss higher at every step. Warm-up states seem to dilute step 1's training.
- K5: loop frozen (K1 = K2 = K4); not moving is the cheapest way to avoid harm. K1 -0.8.
- K7 (late placement A): BIoU and clDice **fall** from K1 to K4 (BIoU 15.24 -> 15.28 mean, clDice 75.42 -> 74.59);
  seed 1 regresses at every step after K2. Late PointRend-style correction does not help the loop.
- Diagnostics: late K2b steps churn (fix about as much as they break); a third of remaining errors are confidently
  wrong; from K2 on the 2% uncertain set overlaps 79-95% with the previous step's.

## Track L: loss aligned with the goal

One change from B0 each.

- **L1. Skeleton recall instead of clDice** **[idea]**
  - Skeleton Recall Loss (Kirchhoff et al., ECCV 2024): 1 - soft recall of the prediction on a slightly
    thickened label skeleton, precomputed once.
  - It never skeletonizes the prediction, so holes can't game it (a hole on the centerline is penalized).
  - Cheaper than soft clDice.
- **L2. Metric-weighted loss** **[idea]**
  - 0.5 IoU-surrogate + 0.3 skeleton recall + 0.2 BIoU-surrogate, with BCE as an anchor.
  - The soft IoU/BIoU flags are implemented and committed, never run.
  - The Lovász hinge (Berman et al., CVPR 2018) is a tighter IoU surrogate than soft Jaccard.
  - Soft BIoU's gradient is about 10x BCE's: keep its weight low.
- **L3. Distance-aware boundary term** **[idea]**
  - Boundary loss (Kervadec et al., MIDL 2019): weight predicted pixels by signed distance to the label edge.
    Far-off false roads cost more, near misses get graded gradients. Addresses the TA's "1 px vs 100 px" point.
  - Cheaper alternatives: distance-weighted BCE, or CascadePSP's Sobel gradient loss.
- **L4. Stress augmentation on** **[done: no gain, -0.25 score; see B0 round]**
  - Matches 20% of the score.
  - Also where H0 is worst, so there is the most to repair, which ties into track K.
- **L5. Auxiliary road orientation** **[idea]**
  - Predict road direction as a training-only output (Batra et al., CVPR 2019). Connectivity signal without a skeleton loss.
- **L6. Per-scale supervision** **[idea]**
  - Coarse map vs downsampled label (CE); full output with boundary terms (CascadePSP).

## Track K: each step improves

One change from B0 each. None of these may weaken K1.

- **K1. Cap the update size** **[done: cap 2 K1->K4 +1.3 but K1 -0.7; cap 4 +0.11 score]**
  - `dy = alpha * tanh(raw / alpha)`: no step can move a logit by more than about alpha.
  - Forces gradual progress, and bounds y, our leading explanation for the `-loop` blow-up (losses around 5e6).
  - Sweep alpha so that K1 stays close to its current value.
- **K2. Multi-strength corruption** **[done: strength (K2b) +0.27 score; edge-shift (K2a) -0.23]**
  - Damage y0 at a random strength, so the step becomes a general "make this mask better" operator.
  - Prior work: SegRefiner (NeurIPS 2023), Cold Diffusion (2022), CascadePSP's perturbed labels.
  - Add **edge-shifting damage** (random dilation/erosion of roads), aimed at the calibration finding above.
  - Training-only: it makes later steps *able* to repair varied states, not better informed.
- **K3. TRM warm-up / random K** **[done: -1.78 score vs K2b, K1 -1.6, no loop gain; retry only with lower prob / fewer warm-up steps]**
  - Implemented as `--nograd-steps 4`: half of the batches run 1-4 `step()` calls without gradient, detach, then the usual 4 steps with gradient and loss, so the step trains on its own later states.
  - Random K per batch is listed in the handout.
- **K4. Uncertainty-weighted loss on each step's input** **[dropped: BCE's gradient sigma(y) - t already weights by error]**
  - Upweight pixels uncertain or wrong in y_{t-1}.
  - PointRend's sampling recipe: mostly uncertain plus some uniform; fully biased did worse than uniform.
- **K5. Monotonicity hinge** **[done as per-pixel `--no-harm-weight 2`: loop frozen, -1.17 score; retry steps >= 2 only, weight ~0.25]**
  - Add lambda * sum max(0, L(y_{t+1}) - L(y_t) + m) on top of the absolute losses, which stay to protect K1.
- **K6. Retry `--yt-aug`** **[done: stable with cap 3, no gain]**
  - With capped y (K1), without changing the step weights at the same time (round 2 confounded the two), at a lower probability.
- **K7. Uncertain-pixel reader inside `step()`** **[done, late placement A (`b0-k7`): -0.97 score, K4-K1 -0.25; early placement B (`b0-k7e`) not implemented, see `loop_improvement_plan.md` "K7 placement"]**, biggest change
  - Each step reads a **limited budget** of uncertain pixels and predicted edges of y_t, with finer features there (PointRend).
  - The set changes every step.
  - Without the budget, step 1 absorbs the ability and later steps stay idle.
  - Untested in a fixed-resolution loop.
- **K8. Local attention in the core** **[idea]**, higher risk to K1
  - Long-range evidence then needs several steps to propagate.
  - Doubles as the handout's "local vs global context" ablation.

## Suggested order

1. **[done]** Loss ladder -> B0; B0 round (L4, K1, K2, gamma).
2. **[done 2026-12-01]** On K2b (`--damage-strength 0.25,1`), 2 seeds each (2-seed means; K2b alone: K1 59.48,
   K4 59.99, K1->K4 +0.52, score 59.74):
   - `b0-k2cap3` (K2b + `--set head.dy_cap=3`): K1 59.16, K4 59.82, K1->K4 **+0.65**, stress 59.39, score 59.58
     (corrected 2026-12-03 from the epoch-40 history). Later steps work more, but K1 drops about 0.3: **-0.16 score vs K2b**. K2b does not protect K1 under a cap.
   - `b0-k2cap3yt` (+ `--yt-aug 0.25`, K6): K1 59.18, K4 59.74, +0.56, stress 59.12, score 59.53. Stable with the
     cap (no blow-up), but no gain over `b0-k2cap3`.
   - **K2b alone remains the best recipe.** About 1.4k holes, normal (`seams.py`).
3. **[done 2026-12-03]** Loop round 1: K3 (`b0-k3`), K5 per-pixel (`b0-noharm`), K7 late (`b0-k7`), flip and
   `unc.py` diagnostics. All worse than K2b (see "Loop round 1"). The cheap options didn't move K4 - K1.
4. **Next (proposed, wait for go):**
   - Loss track, one change from K2b each: L2-lite (soft BIoU, low weight) and the boundary losses
     (L3 distance-weighted BCE or the Sobel gradient loss); then L1 skeleton recall.
   - Loop track: K7 early placement B (`b0-k7e`) or the z4 "visited" channel (the uncertain set barely changes after
     K2); image CNN focus (`image_cnn_focus.md`): options 1 (`b0-cnncat`, 59.47) and 2 (`b0-spade`, 59.43) **[done 2026-12-04: neither beats K2b, no reliable loop gain]**, option 4 to revisit;
     retries of K5 (steps >= 2, weight ~0.25) and K3 (lower prob) only if cheap.
   - Open review: the "cap2 late steps + K2b step 1" target (`loop_improvement_plan.md`).
6. **[held]** Longer training (60 epochs) for B0 and K2b.
7. **[held, after choosing 1-2 best setups]** Capacity. attempt11 uses 3.16M of the 5M core cap and 4.03M of the
   10M total (attempt10: 4.74M / 5.67M). Grow the parts that proved effective, not core depth (4 layers = 6):
   image CNN (11k params, one of the two most important parts in the ablation), the dense head's full-res stack (214k), the K7 point head,
   z channels. Full-res modules cost compute (H x W x channels^2) more than parameters: check job time and 1024 px
   inference memory. Confirm with the TA whether the caps count only the refiner.

Constraints (GPU hours, deadline, 5M core-parameter cap) are not applied yet.
