# Recursion: what the plan is missing (2026-12-06)

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Goal: steps 2-4 should keep improving the mask (K1 -> K2 -> K4) without costing K1. Baseline **K2b**: K4 - K1 about
+0.5, score 59.74. So far every change (caps, yt-aug, no-grad warm-up, no-harm, point head, image conditioning, A1 token
carry, U-Net trunk) failed to grow K4 - K1 without hurting K1; T2 (supervise to step 6) is neutral. Mostly we have tried
changes and read the score. We have not yet diagnosed **why** later steps have little to do, and the measurement is weak.
Context: [`loop_architecture_review.md`](loop_architecture_review.md), [`loop_improvement_plan.md`](loop_improvement_plan.md).

## 1. Measurement we can trust

- **The loop diagnostics see rural tiles only.** `diag_*` (K8, reset, no-feedback, dy/dz) use `val_rows[:50]`
  (`train.py:528`): the first 50 fold-0 validation tiles, which are **all rural**, and score about 4 points above full
  validation (K2b diag K4 64.5 / 63.4 vs val K4 59.94 / 60.04). Compare these drops within a run only, never against
  `val_quality_*`.
  Change: a seeded, rural/urban-balanced set of about 200 tiles. (This breaks comparability with past diagnostics, so do
  it once, deliberately.)
- **Underpowered comparisons.** Effects of 0.1-0.5 against a seed spread of 0.5-0.8, with 2 seeds. Use paired per-image
  K4 - K1 deltas between runs (`diag/compare.py` / `compare_k2b`) instead of seed means.
- **No written success criterion.** Proposed: K4 - K1 >= +1.0 on full validation, K1 within noise of K2b, K8 >= K4,
  12-check loop correctness kept.

## 2. Diagnosis: where could later steps help?

- **Headroom.** After K1, which errors remain (missed segments, false positives, gaps in roads, boundary), and which ones
  does step 2+ fix or break? `diag/flips.py` measures this per transition (fixed / broken pixels by region and domain,
  skeleton coverage, images that get worse) over the full fold; `diag/unc.py` gives the error makeup (confidently wrong
  vs edge band). Status: K2b s0 done; K2b s1 queued (flips 9119230, unc 9119231); flips also chained for every new run.
- **Oracle test (not built).** Feed ground truth with K1-style damage and check whether a step can repair it. If it can't,
  the loop lacks *information* (architecture problem), not training (loss / optimization problem). This decides between
  items 4 and 5.

## 3. Is recursion buying anything over depth?

- **Equal-compute control (not run).** 4 steps x 4 layers vs one pass of a deeper core at the same compute. If one deep
  pass matches K4, the loop is only extra depth, and the target behaviour has to be defined differently.

## 4. Untested knobs in how the loop trains

- **`detach_y` has been on since attempt7 and was never ablated.** `unroll()` feeds back `y_t.detach()` (`train.py:90`),
  RAFT-style: each step learns to improve whatever mask it is handed, but no gradient from a later step reaches an earlier
  one through y; z is the only cross-step path. With every step graded on absolute quality, step 1's best strategy is to
  do everything itself, which matches "steps 2-4 idle". Standard in RAFT (flow detached, hidden state not); TRM detaches
  between supervision steps but backprops fully within one recursion.
  Run: **`attempt11-k2b-nodetach`** = K2b with `detach_y` false (preset `experiments/attempt11_nodetach.json`, no code
  change), 40 epochs, 2 seeds, EMA: train 9119222 / 9119227, seams 9119224 / 9119228, flips 9119225 / 9119229, unc
  9119226. Win: K4 - K1 clearly above +0.5 with K1 within noise. Risk: step 1 gets worse to set up later steps (K1 is
  20% of the score). Fallbacks: detach only step 1, or scale the gradient through y (e.g. x0.1).
- **No loss aims later steps at K1's mistakes.** Every step is graded on absolute quality, so later steps are rewarded
  mostly for repeating K1. The per-pixel no-harm loss froze the loop. Untried: weight later-step loss on pixels that are
  wrong at K1.

## 5. New information per step

- Every step sees the same input except y and z. RAFT and TRM succeed partly because each step looks something up
  indexed by the current estimate. Ours: the early-placement point reader **K7e** (read uncertain pixels before the dense
  update), designed in `loop_improvement_plan.md` "K7 placement", not implemented. Without something like it, later
  steps can only rearrange what step 1 already saw.

## Order

1. Fix measurement (item 1): code change, wait for go.
2. Read flips / unc (item 2) for K2b, T2, no-detach; build the oracle test.
3. One-change runs on K2b: no-detach (queued), equal-compute control.
4. Depending on 2: information-limited -> K7e; training-limited -> K1-error-weighted later-step loss, A1 + T2.

Running alongside (training length / capacity, not recursion directly): `k2b-e80`, `k2b-t2-e80`, `k2b-unetmid-e80`
(see `loop_architecture_review.md`).
