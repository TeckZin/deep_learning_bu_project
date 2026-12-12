# Loop improvement: making K1 -> K2 -> K4 clearly better

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Status: round 1 finished 2026-12-03, all worse than K2b. Track K in `next_steps_loss_and_iteration.md` (same K-numbers).
Baselines: B0 (edge4 + dice 0.25, no clDice) score 59.47, K4-K1 +0.28; **K2b** (B0 + `--damage-strength 0.25,1`)
score **59.74**, K4-K1 +0.52.

## Goal

The 12 loop-correctness checks are the minimum. We want **clear** K1 -> K2 -> K4 gains **without lowering K1**
(20% of the score). So far every way of forcing later steps to work (BCE-only, caps, gamma) costs K1 about as much
as it adds at K4.

Why the loop idles: every step sees the same image and features, and the core attends globally, so step 1 can
solve everything and later steps hold. Two ways out: **(1) each step sees something new** (depends on y_t), or
**(2) training rewards improving on the previous step**.

## Round 1 (fold 0, 40 epochs, on K2b, 2 seeds)

| Run (seed 0 / 1) | Change | K1 | K4 | Score | K4 - K1 | Outcome |
|---|---|---|---|---|---|---|
| K2b `b0-k2str` | reference | 59.42 / 59.53 | 59.94 / 60.04 | 59.70 / 59.77 | +0.52 / +0.51 | |
| K7 `b0-k7` | `--set point.use=true`: point head after the dense update corrects the 2% most uncertain pixels (+117k params) | 58.96 / 59.09 | 58.98 / 58.59 | 58.88 / 58.66 | +0.02 / -0.51 | BIoU and clDice fall K1 -> K4. Late (PointRend) placement doesn't help |
| K5 `b0-noharm` | `--no-harm-weight 2`: extra loss on pixels a step made worse | 58.80 / 58.54 | 58.83 / 58.55 | 58.71 / 58.42 | +0.03 / +0.01 | **Loop frozen**: not moving is the cheapest way to avoid harm. K1 -0.8 |
| K3 `b0-k3` | `--nograd-steps 4`: half the batches run 1-4 no-grad steps first | 57.40 / 58.45 | 57.71 / 58.45 | 57.55 / 58.36 | +0.31 / 0.00 | K1 -1.6, train loss higher at every step |

Retries, if any: K5 on steps >= 2 only at weight about 0.25 (check that pixels keep moving); K3 with a lower
probability or fewer warm-up steps.

Code: `train.py` (`--nograd-steps`, `--nograd-prob`, `--no-harm-weight`), `losses.no_harm_loss`,
`submission/point_head.py`. Diagnostics on the SCC: `code/fdzeolla/diag/flips.py`, `unc.py` ->
`runs/<run>/fold0/{flips,unc}/`.

## Diagnostics

**Flips** (fixed / broken in ppm of valid pixels, share of pixels moved; ordinary set, stress the same):

| Model | K1 -> K4 | K1->2 | K2->3 | K3->4 | K4->6 |
|---|---|---|---|---|---|
| attempt11 (clDice, pinhole model) | 60.14 -> 60.27 | 983 / 998, 1.2% | 304 / 293, 0.26% | 153 / 177, 0.08% | 512 / 865 |
| K2b | 59.42 -> 59.94 | 1721 / 1507, 2.3% | 621 / 594, 0.58% | 352 / 366, 0.17% | 663 / 778 |
| cap2 | 58.52 -> 59.89 | 2784 / 2337, 3.1% | 1335 / 1323, 1.4% | 704 / 709, 0.58% | 765 / 1007 |

- K2b's late steps **churn**: they fix about as much as they break. B0 is the same.
- **cap2 is the only model that really iterates**: clDice rises every step (74.96 -> 76.69); late steps fix edges and
  centrelines and break interior or background pixels. Cost: K1 -0.9 vs K2b.
- All models drift past K4, mostly through new background false positives.

**Uncertainty (`unc.py` on K2b):**
- From K1 on, errors are 1.85% of pixels; **about 35% are confidently wrong** (p < 0.1 or > 0.9), so no uncertainty budget finds them.
- Only about 35% of errors are in the 3-px true edge band; the rest are missed or false road pieces.
- A 2% uncertainty budget recalls about 30% of errors (5%: 55%, 10%: 75%). A predicted-edge band (r = 2, 1.2% of
  pixels) recalls 25%, which is more efficient per pixel.
- **From K2 on, steps re-read the same uncertain pixels** (overlap with the previous K: 44 / 79 / 92 / 95%).

## Open target: cap2's late steps with K2b's step 1

> **REVIEW (Francesco, open):**
> 1. **Catch-up?** cap2's late gain may just finish work the cap stopped step 1 from doing; it only ties K2b at K4.
>    The same-image comparison (`attempt11_k2b_cap2_b0_compare/`) points that way: on the 50 images with the largest
>    late gain, cap2's K1 is 8.6 behind K2b and steps 2-4 add 15.9; over all road images, its K4 vs K2b is +0.12 (a tie).
>    Still to do: an inference-only probe on K2b (cap dy from step 2 on, no training).
> 2. **Holes** (`seams.py`, K1 / K4): H0 41; B0 1,115 / 1,549; K2b 915 / **1,637**; cap2 959 / 982. K2b adds about 700
>    holes over the loop, so check hole-filled clDice per K before trusting a late centreline gain.

Ideas (untested): limit updates by input confidence instead of step index; a training-only cap or no-harm from step 2 on.

## K7 placement (if K7 is retried)

The late point head (A) never reaches the core or z, and the next step sees it only as a few changed pixels averaged
into 16x16 patches. Options, one change per run:

| Placement | What changes | For | Against |
|---|---|---|---|
| **A. Late** (`b0-k7`, tested: -0.97 score) | After the dense update: the 2% of pixels with smallest abs(y') get y_t+1 = y' + delta | Pixel-exact; simplest | Fine detail never informs reasoning or memory; a sharpening step more than an iteration step |
| **B. Early into tokens** (`b0-k7e`, not implemented) | Before the tokenizer: pick the 2% most uncertain pixels of **y_t**. Embed each (5x5 RGB, image-CNN edges, LN(x), z_t, y_t, its offset inside the patch) with an MLP, average per patch (+ a count), add to the patch token with a zero-initialized Linear | The core reasons with "what the fine detail looks like where I'm unsure"; the core's input changes with y_t, which is the "each step sees something new" goal | The fine read is compressed to the 16-px token; pixel placement is still up to the dense head |
| **C. Middle, into the dense head** | Between the core and the head: point embeddings (using the core's output token) scattered into a sparse full-res map added to the conv stack's input | The dense CNN spreads the fine evidence to nearby pixels; z_t+1 is computed from it | The core still doesn't see it |
| **D. Early read + late correction** | B and A together | Both reasoning and pixel precision | Two changes at once: test B alone first |

z options: z1 gated early write of the point embeddings into their z cells; z3 late write of what the head changed;
**z4 a "visited" channel**, so selection uses uncertainty minus visited and later steps read new pixels. Given the
79-95% overlap, z4 (or selecting by predicted edges) comes first.
Constraints: z stays bounded (tanh + gate); everything stays inside `step()` (TA ruling).

## Image CNN focus

See `image_cnn_focus.md`: four ways to make the image CNN depend on y_t / z_t so each step sees something new.
