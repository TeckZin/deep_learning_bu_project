# attempt11: results

Design: [`attempt11_design.md`](../historical/attempt11_design.md) (architecture, plus B0 and K2b in "Current recipe"). Detailed run logs:
[`next_steps_loss_and_iteration.md`](DatedDevelopmentPlans/next_steps_loss_and_iteration.md) (loss ladder, B0 round, track L/K ideas) and [`loop_improvement_plan.md`](DatedDevelopmentPlans/loop_improvement_plan.md)
(loop round 1, flip and uncertainty diagnostics). This page is the summary.

All runs: fold 0 held out (839 images), 40 epochs, attempt11 architecture (4-layer core, bilinear head C,
off-grid damage), 2 seeds (`-s1` = seed 1). Run folders: `runs/fdzeolla-attempt11-<name>/fold0/` on the SCC.
Quality = 0.5 IoU + 0.3 clDice + 0.2 BIoU, pooled over all pixels of the fold.
**Score** = the leaderboard formula: 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4.
The two seeds of one setup differ by about 0.3-0.4 (up to 1.2), so smaller differences are noise.

## Summary

| Model | Score (seed 0 / 1) | K1 | K4 | K4 - K1 | Notes |
|---|---|---|---|---|---|
| attempt10 (previous submission) | | 59.59 | 59.86 | +0.27 | Leaderboard 46.16, 2nd of 12; clDice inflated by pinholes |
| attempt11, original loss (R3) | 59.79 / 59.70 | 59.79 | 59.96 | +0.17 | about 124k pinholes; excluded from conclusions |
| B0 `d025` | 59.42 / 59.51 | 59.35 | 59.63 | +0.28 | New loss baseline, no pinholes |
| **K2b `b0-k2str`** | **59.70 / 59.77** | 59.48 | **59.99** | +0.52 | **Submitted** (seed 1), 2026-12-02 |

K1, K4 and K4 - K1 are 2-seed means (attempt10: 1 seed). K2b's leaderboard score was not known when this was
written.

Main findings:
1. **The seam-free head (C) and 4 layers work.** No grid artifacts, 62k fewer head parameters, same quality.
2. **Soft clDice games the metric with 1-px holes** ([`cldice_pinholes.md`](cldice_pinholes.md)). Removing it and lowering Dice
   (B0) gives honest masks at nearly the same score.
3. **Training on damage of random strength (K2b) is the only change that clearly beat B0** (+0.27).
4. **Making later steps do more has always cost K1** about as much as it added at K4 (BCE-only, update caps,
   no-grad warm-up, no-harm loss, point head). The loop still adds only about +0.5 from K1 to K4.

## Round 1: head choice (original loss)

| Run | Head | K=4 | BIoU | clDice |
|---|---|---|---|---|
| `attempt11` / `-s1` | C, bilinear 4x4 per token | 60.06 / 59.85 | about 12.9 | about 80.9 |
| `attempt11-overlap` / `-s1` | D, overlapping 32x32 blocks | 60.10 / 59.02 | | |

C chosen: better mean, seeds agree, fewer parameters. The seams are gone (logit jump across block edges 2.31 ->
0.82), but the holes are not (124k): they come from the clDice loss, not the head.

## Round 2: loop and loss

| Run | Change | K=4 | Finding |
|---|---|---|---|
| `-loop` / `-s1` | `--yt-aug 0.5` + rising step weights | 58.39 / 59.16 | Unstable: step 2-4 losses spike to about 5e6, 40-50% of iterations clipped |
| `-bce` / `-s1` | BCE only | 59.40 / 58.21 | Iterates (K1 -> K4 +1.38 / +0.60) but K1 about 2 points lower; almost no pinholes |

## Loss ladder -> B0

| Loss | K=4 (2 seeds) | K1 -> K4 | Holes |
|---|---|---|---|
| BCE | 59.40 / 58.21 | +1.38 / +0.60 | about 1.2k |
| BCE + Dice | 58.22 / 58.09 | flat | 2,230 / 527 |
| BCE edge x4 + Dice | 58.97 / 59.09 | flat | 611 / 951 |
| BCE edge x4 + Dice + 0.2 clDice (R3) | 60.06 / 59.85 (hole-filled 59.61 / 59.15) | flat | about 124k |
| BCE edge x4 + Dice 0 | 58.69 / 58.84 | +1.00 / +0.54 | |
| **BCE edge x4 + Dice 0.25 = B0** | **59.65 / 59.60** | +0.42 / +0.13 | about 1.1-1.5k |
| BCE edge x4 + Dice 0.5 | 59.49 / 59.29 | +0.29 / +0.08 | |

Dice idles later steps (the higher its weight, the flatter K1 -> K4). Once holes are filled, B0 beats the
clDice loss (59.63 vs 59.38). Calibration (`calib.py`): runs with Dice are calibrated at threshold 0.5;
BCE-only under-predicts road.

## One change from B0 (2-seed means)

| Run | Change | K1 | K4 | K4 - K1 | Stress K4 | Score | vs B0 |
|---|---|---|---|---|---|---|---|
| B0 `d025` | | 59.35 | 59.63 | +0.28 | 59.08 | 59.47 | |
| **K2b `b0-k2str`** | `--damage-strength 0.25,1` | 59.48 | **59.99** | +0.52 | **59.36** | **59.74** | **+0.27** |
| `b0-cap4` | `--set head.dy_cap=4` | 59.24 | 59.84 | +0.60 | 59.27 | 59.58 | +0.11 |
| `b0-cap2` | `--set head.dy_cap=2` | 58.64 | 59.93 | **+1.30** | 59.21 | 59.48 | +0.01 |
| `b0-gamma05` | `--step-weights 0.125,0.25,0.5,1` | 59.08 | 59.54 | +0.46 | 59.12 | 59.37 | -0.10 |
| `b0-k2edge` | dilate/erode damage kinds | 58.90 | 59.46 | +0.56 | 58.99 | 59.24 | -0.23 |
| `b0-stress` | `--stress-aug 0.3` | 59.10 | 59.31 | +0.22 | 59.03 | 59.22 | -0.25 |

## On top of K2b

| Run | Change | K1 | K4 | K4 - K1 | Score | vs K2b |
|---|---|---|---|---|---|---|
| `b0-k2cap3` | + `dy_cap=3` | 59.16 | 59.82 | +0.65 | 59.58 | -0.16 |
| `b0-k2cap3yt` | + `dy_cap=3` + `--yt-aug 0.25` | 59.18 | 59.74 | +0.56 | 59.53 | -0.21 |
| `b0-k3` | + `--nograd-steps 4` (no-grad warm-up) | 57.93 | 58.08 | +0.16 | 57.96 | -1.78 |
| `b0-noharm` | + `--no-harm-weight 2` | 58.67 | 58.69 | +0.02 | 58.57 | -1.17 |
| `b0-k7` | + `point.use` (point head after the dense update) | 59.03 | 58.79 | -0.24 | 58.77 | -0.97 |

- Caps make later steps work but lower K1; with `--yt-aug` the cap keeps training stable, with no gain.
- The no-harm loss freezes the loop (K1 = K2 = K4): never changing is the cheapest way never to harm.
- The no-grad warm-up costs K1 (-1.6) with no later gain.
- The point head placed after the dense update doesn't help; earlier placements are open
  ([`loop_improvement_plan.md`](DatedDevelopmentPlans/loop_improvement_plan.md), "K7 placement").

## Diagnostics on K2b

- **Flips** (`flips.py`): later steps churn rather than idle. K2->3 fixes 621 and breaks 594 pixels per
  million; K3->4 352 vs 366. Past K4 the loop drifts toward new false road.
- **Uncertainty** (`unc.py`): 1.85% of pixels are wrong at K4; about a third of those are confidently wrong,
  and two thirds lie more than 3 px from a true edge (missing or false road pieces, not edge placement).
  From K2 on, each step's most uncertain 2% of pixels are 79-95% the same as the previous step's.
- **Holes** ([`seams.py`](../../project_a/cli/seams.py), K1 / K4): H0 41, B0 1,115 / 1,549, K2b 915 / 1,637, cap2 959 / 982.
- **Same images, three runs** ([`attempt11_k2b_cap2_b0_compare/`](attempt11_k2b_cap2_b0_compare/README.md)):
  - cap2's large late gain is mostly catch-up from a capped step 1; at K4 it ties K2b (+0.12 per image).
  - K2b removes road more readily than B0. That helps on near-empty images (+8 rural, +5 urban) and hurts on
    thin roads (1-3% road, about -2.5).

## Curves and examples

| Model | Curves | Example panels |
|---|---|---|
| attempt10 | [`attempt10_curves/`](attempt10_curves/README.md) | [`attempt10_examples/`](attempt10_examples/README.md) |
| attempt11, original loss | | [`attempt11_examples/`](attempt11_examples/README.md) |
| B0 (seed 1) | [`attempt11_b0_curves/`](attempt11_b0_curves/README.md) | [`attempt11_b0_examples/`](attempt11_b0_examples/README.md) |
| K2b (seed 1, submitted) | [`attempt11_k2b_curves/`](attempt11_k2b_curves/README.md) | [`attempt11_k2b_examples/`](attempt11_k2b_examples/README.md) |
| cap2 (seed 1) | [`attempt11_cap2_curves/`](attempt11_cap2_curves/README.md) | [`attempt11_cap2_examples/`](attempt11_cap2_examples/README.md) |
| B0 vs K2b vs cap2, same images | | [`attempt11_k2b_cap2_b0_compare/`](attempt11_k2b_cap2_b0_compare/README.md) |

## Submission

| | |
|---|---|
| Model | `fdzeolla-attempt11-b0-k2str-s1`, epoch 40, trained on folds 1-4 with the fold-0 out-of-fold H0 |
| Training | job 9026625, 1x L40S, about 3h10m; 4,027,010 parameters (core 3,159,552) |
| Bundle (SCC) | `submissions/attempt11_k2b_fold0/` and `.zip`; local copy `project_a/cli/dist/attempt11_k2b_fold0.zip` (git-ignored) |
| Check | export job 9065799: the unzipped bundle ran on 2 images and on one single image file, masks for K = 0, 1, 2, 4, 6, 8 |
| Fold 0 | K1 / K2 / K4 quality 59.53 / 59.85 / 60.04, stress K4 59.40; every metric improves at every step |

## Open

- Later steps: no tested change has made K1 -> K4 clearly larger without lowering K1. Next candidates are in
  [`loop_improvement_plan.md`](DatedDevelopmentPlans/loop_improvement_plan.md) (point head read early into the tokens, a "visited" signal, no-harm on steps 2+
  only at a low weight).
- Loss: skeleton recall instead of clDice, a low-weight soft BIoU, distance-aware boundary loss
  ([`next_steps_loss_and_iteration.md`](DatedDevelopmentPlans/next_steps_loss_and_iteration.md), track L).
- Held: 60-epoch training, larger image CNN or head, retraining on all folds for the final bundle.
