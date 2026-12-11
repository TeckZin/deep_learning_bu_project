# Plan from here: loop, scale, length, ablations, images (updated 2026-12-03)

> **Historical note.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../README.md) and [architecture_timeline.md](../experiments/architecture_timeline.md).


Current best: **K2b** (attempt11 + B0 loss + `--damage-strength 0.25,1`), fold 0, 40 epochs: score 59.74
(seeds 59.70 / 59.77), K1 -> K4 +0.52. Recipe and flags: [`attempt11_design.md`](attempt11_design.md);
all runs: [`attempt11_results.md`](../experiments/attempt11_results.md); loop work: [`loop_improvement_plan.md`](../experiments/DatedDevelopmentPlans/loop_improvement_plan.md).
How to submit runs on the SCC: [`../SCC.md`](../SCC.md).

The plan, in order:

1. Find better recursive performance (clear K1 -> K2 -> K4 gains).
2. Scale up: (a) more parameters where they help most, (b) train longer while validation still improves.
3. Ablate the best model, to explain what each part does.
4. Show test images per model and per ablation, for interpretation.

Rules for every run:
- fold 0, 2 seeds, compared to K2b.
- Report the score proxy (0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4) **and** the per-step gains
  (K0 -> K1, K1 -> K2, K2 -> K4; IoU / clDice / BIoU; ordinary + stress).
- Seed spread is about ±0.3-0.4, so a smaller difference is noise.

## 1. Better recursive performance

**Goal.** Clear gains at K1 -> K2 -> K4 without shrinking K0 -> K1 (H0 55.64 -> K1 about 59.5).
- Passing all 12 loop checks is the minimum, not the goal.
- K2b's K4 - K1 = +0.52 is the number to beat.

**What we know (round 1, [`loop_improvement_plan.md`](../experiments/DatedDevelopmentPlans/loop_improvement_plan.md)):**
- Late steps churn: they fix about as many pixels as they break (K2->3: 621 fixed vs 594 broken ppm).
- From K2 on, steps re-read the same uncertain pixels (79-95% overlap with the previous K).
- Every way of forcing later steps to work so far costs K1 about as much as it gains at K4:
  - BCE-only, the dy caps, K3 (no-grad warm-up: K1 -1.6), no-harm loss (loop frozen)
  - late point head K7 (58.88)
- cap2 is the only model that clearly iterates (clDice rises at every step), but at K4 it only ties K2b.

**Next candidates (one change per run, on K2b):**
- No-harm loss on steps >= 2 only, weight about 0.25. Check that the share of moved pixels stays at K2b's level.
- K7 early placement (point read -> core tokens, `b0-k7e`), then a "visited" z channel (z4) so later steps look at
  new pixels.
- K3 with a lower warm-up probability or fewer warm-up steps.

**Exit.** Pick the recipe with the best K4 - K1 whose K1 holds and whose score is at least K2b's. If none beats
K2b by more than the seed spread, keep K2b and move on: steps 2-4 don't depend on this one finishing.

## 2a. Scale up parameters where they help most

- **The core can't grow.** It is at 4.74M of the 5M cap.
  - Depth doesn't help anyway: 4 layers 59.91 = 6 layers 59.86.
  - MoE was ruled out for the same cap.
- **Grow the parts that `step()` reads every iteration**, since they can feed later steps:
  - **Image CNN.** The largest ablation effect for its size: 11k params, -1.47 without it.
  - **z channels.** The loop's memory.
  - **Full-res head.**
- **Checks for each capacity run:**
  - Job time: 40 epochs = 3.15 h now.
  - Memory at 1024 px inference.
  - Per-step gains, not only K1. If a capacity run raises only K1, K4 - K1 shrinks and it does not meet the goal.
- One direction-check run at 40 epochs first, then the winner at the length chosen in 2b.

## 2b. Train longer while validation still improves

**Evidence (history.csv on SCC).** Validation quality at K4, every 10 epochs:

| Run | ep 20 | ep 30 | ep 40 | 30 -> 40 |
|---|---|---|---|---|
| B0 (`d025`) | 57.20 | 58.92 | 59.65 | +0.74 |
| K2b seed 0 | 57.41 | 59.07 | 59.94 | +0.87 |
| K2b seed 1 | 58.63 | 59.90 | 60.04 | +0.15 |

- Every run's best epoch is its last. Two of three still gained about +0.8 in the last 10 epochs.
- But the LR reaches its cosine floor at epoch 40, so a rise at the end doesn't by itself prove undertraining. Only a
  longer schedule can show it.

**Run:**
- K2b with `--epochs 60`, as a fresh run (new `--run` name), so cosine stretches over 60 epochs.
  - About 4.7 h, which fits the 12 h job limit.
  - Don't resume the 40-epoch run: the schedule would re-heat.
- If 60 beats 40 by more than the seed spread and is still rising, try 80 (about 6.3 h).
- Watch the per-step gains here too. Longer training may help only K1.

## 3. Ablate the best model

**Model.** The best model from steps 1-2. Each ablation removes or freezes one part, keeping everything else the same.

**Which ablations.** Pick the list from the handout's ablation requirements and the parts we changed. Candidates:
- z reset between steps (no memory)
- y not fed back
- image CNN off
- RoPE off
- fewer core layers
- training without y0 damage / with full-strength damage only
- K beyond 4 at inference (drift)

**What to report.** Score, per-step gains and the 12 loop checks for each.

**What we already have** from earlier ablations (attempt10/11): the image CNN and RoPE matter most, and 4 layers = 6.
Rerun on the final model so the numbers are comparable.

## 4. Interpretation images per model and ablation

**Purpose.** Show what each model and ablation changes, on the same images.
- Per image: H0, then K1 / K2 / K4, and the error map (missed road / false road).
- Pick images where models disagree most, plus near-empty and thin-road images (where K2b and B0 differ).

**Tools:**
- `examples.py` for per-run galleries.
- `diag/compare.py` on the SCC for same-image comparisons. Example output:
  [`attempt11_k2b_cap2_b0_compare/`](../experiments/attempt11_k2b_cap2_b0_compare/README.md).
- `curves.py` for training curves.
