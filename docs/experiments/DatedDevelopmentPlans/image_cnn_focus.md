# Image CNN focus: letting each step look somewhere different

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Status: options 1 and 2 **done 2026-12-04: neither beats K2b** (both about -0.3 score, smaller K4 - K1; see "Runs").
Option 4 to revisit; option 3 parked.
Part of the loop track (`loop_improvement_plan.md`); baseline K2b (score 59.74, K4 - K1 +0.52).
Papers: `../Papers/FiLM.pdf` (Perez et al. 2018), `../Papers/SPADE.pdf` (Park et al. 2019).

## Motivation

The image CNN (`submission/image.py`, 3 convs, 24 ch, about 11k params) runs inside `step()`
(`submission/model.py`), but its only input is the image, so its edge features E are **identical at every step**:
steps 2-4 recompute the same thing and nothing tells the CNN where to look. Making it focus means letting y_t, z_t or
the core decide *where* it looks or *what* it computes. The image CNN was one of the two most important parts in the
ablation, so this is a natural place to make each step see something new.

## Options

Loop-specific means the option gives later steps input that step 1 could not use, or stops step 1 from doing
everything. Options that are not loop-specific may still help, but most likely at K1.

| Option | Change | For | Against |
|---|---|---|---|
| **1. Loop state as input** (bottom-up; loop-specific: weakly) | `ImageCNN(cat[image, p_t, 4p_t(1-p_t), up(z_t)])` | E now depends on the current mask ("edges next to where I think road ends"). +3.9k params, almost no extra compute. Smallest test of "does a CNN that sees y_t help?" | Same CNN everywhere; the focus has to be learned from 3 small convs |
| **2. Loop state steers the CNN** (SPADE; loop-specific: partly) | After each CNN conv: `h = conv(h) * (1 + gamma) + beta`, with per-pixel gamma, beta from a small conv net on `[p_t, 4p_t(1-p_t), up(z_t)]`. z_t is written by the head from the core's output, so it carries the previous step's core decisions | The loop state decides per pixel which CNN channels to amplify, switch off or negate (FiLM: gamma does most of the work, keep it unrestricted). At step 1 z_0 has no core input, so the steering only really starts at step 2 | Still no budget: step 1 can use it too. The core's tokens of the *same* step can't steer (the CNN runs before the core) |
| **3. Weighted pooling** into tokens (loop-specific: weakly) | Replace the per-patch mean of E in the tokenizer with `softmax(w(p_t, z_t))` weights within each patch | The token summarizes the pixels the model is unsure about, not a 256-pixel average that hides a 2-px edge. Cheap version of K7 placement B, without point sampling | CNN unchanged; only what reaches the core changes |
| **4. Glimpses** (loop-specific: **yes**, with budget + visited) | Each step picks the top-k patches (uncertainty, predicted edges, or not yet visited via z4); a deeper/wider CNN runs only there, at full or higher resolution, and writes into those tokens or z | The only option that adds capacity where it is needed; a much larger CNN than 11k params is affordable on a few patches. With "visited", each step looks at **different** areas (recurrent visual attention, Mnih et al. 2014) | Most code; top-k selection has no gradient (the CNN learns only from what it saw, as in PointRend); 1024-px inference compute and memory to check |

## What the error diagnostics imply

(`unc.py` on K2b at K4, 1.85% of pixels wrong):
- About 35% of errors are within 3 px of a true edge (boundary placement). About 65% are further away: whole missed
  road segments or false road pieces on background (roads are about 39 px wide).
- About 35% of errors are confidently wrong (p < 0.1 or > 0.9). These likely overlap with the missed / false pieces.
- **Uncertainty-based focus** can only find errors the model already doubts: a 2% budget catches about 30%.
- **Predicted edges** are more efficient per pixel (1.2% of pixels catch 25%) but share the blind spot: a road the
  model missed entirely has no predicted edge near it.
- **"Visited"** helps through coverage: today steps re-read the same pixels, so 4 steps x 2% cover little more than
  2%. With new pixels per step, about 8% would be covered, and a 5-10% budget catches about 55-75% of errors.
- **Learned focus** (options 1, 2, 4 with learned picking) is the only kind that could in principle reach the
  confidently wrong pieces, by looking where the image disagrees with the mask. Untested.

## Runs (launched 2026-12-03, fold 0, 40 epochs, on K2b, 2 seeds)

Code: `image.cond` in `submission/config.py` (`none` default, so old checkpoints load unchanged; `concat`; `spade`),
`ImageCNN` in `submission/image.py` (SPADE trunk: 1 conv 18 -> 16 ch; one zero-initialized 3x3 conv per CNN layer
-> gamma, beta, so `spade` starts as `none`), `model.py` passes y_t and z_t. Tests: `tests/test_image_cond.py`.
No normalization in the CNN (unlike SPADE), so the base CNN is the same as K2b's.

Flags: K2b (`attempt11.json --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1`) + `--set image.cond=...`.

| Run | Option | Extra params | Train jobs (s0 / s1) | Diagnostics (held) | Result |
|---|---|---|---|---|---|
| `b0-cnncat` | 1, concat | +3.9k | 9089959 / 9089963 | seams, flips (both seeds); unc (s0) | score 59.47, -0.27 vs K2b |
| `b0-spade` | 2, SPADE | +23.5k | 9089966 / 9089970 | seams, flips (both seeds); unc (s0) | score 59.43, -0.31 vs K2b |

### Results (2026-12-04, epoch 40, ordinary set unless stated; stress shows the same pattern)

| Run (seed 0 / 1) | K1 | K4 | K4 - K1 | Stress K4 | Score | BIoU K1 -> K4 | Holes K1 -> K4 |
|---|---|---|---|---|---|---|---|
| K2b | 59.42 / 59.53 | 59.94 / 60.04 | +0.52 / +0.51 | 59.32 / 59.40 | **59.70 / 59.77** | 15.62 -> 16.20 / 15.55 -> 16.24 | 915 -> 1,637 / 824 -> 1,011 |
| concat | 59.33 / 59.18 | 59.95 / 59.37 | +0.62 / +0.20 | 59.55 / 58.85 | 59.73 / 59.20 | 15.33 -> 16.11 / 15.31 -> 15.85 | 836 -> 856 / 732 -> 1,169 |
| SPADE | 59.43 / 59.11 | 59.62 / 59.69 | +0.18 / +0.57 | 59.01 / 59.00 | 59.45 / 59.41 | 16.01 -> **16.74** / 15.57 -> **16.42** | 949 -> 1,174 / 1,025 -> 1,421 |

2-seed means: K2b K1 59.48, K4 59.99, K4 - K1 +0.52, score 59.74; concat 59.26 / 59.66 / +0.41 / 59.47; SPADE 59.27 /
59.66 / +0.38 / 59.43.

Flips, net fixed - broken (ppm) per transition (K2b: seed 0 only):

| Run | K1->2 | K2->3 | K3->4 | K4->6 |
|---|---|---|---|---|
| K2b s0 | +214 | +27 | -14 | -116 |
| concat s0 / s1 | +447 / +48 | +118 / +59 | -27 / +8 | -299 / -204 |
| SPADE s0 / s1 | -64 / +255 | -12 / +72 | -37 / +9 | -208 / -207 |

`unc.py` (s0, K4): errors 1.87% (concat) / 1.91% (SPADE) vs 1.85%; 36-38% confidently wrong vs 35%; 2% uncertain set
overlap with the previous step 80 / 91 / 94% at K2 / K3 / K4, the same as K2b (79 / 92 / 95%).

Training: stable, no LR issue. `grad_image` 0.054-0.078 at epoch 40 vs K2b 0.04, clip rate 0.5-1.2% (K2b 0.5-0.7%).
SPADE's gamma/beta convs moved well off zero (mean abs weight 0.02-0.03; CNN convs 0.035-0.09), so the
conditioning was used.

**Readings:**
- **Neither wins.** Both lose about 0.3 score and both lower K1 (about -0.2) and K4 (about -0.3). Seed spread is about
  ±0.3, but all four seeds have K4 below both K2b seeds except concat s0 (tie).
- **No reliable loop gain.** Mean K4 - K1 is smaller than K2b's. Concat s0 looked promising (net +447 / +118 at K1->2 /
  K2->3, holes flat), but seed 1 didn't repeat it (+48 / +59, +437 holes). Step 4 still churns in every run, and all
  drift more past K4 than K2b.
- **The steps still re-read the same pixels** (uncertain-set overlap unchanged). Telling the CNN about y_t doesn't make
  later steps look somewhere new: no budget forces it.
- **SPADE has the best BIoU** (K4 16.58 mean vs K2b 16.22, up at K1 too), paid for elsewhere (clDice, IoU). A boundary
  benefit worth remembering for the scaling plan, not a reason to adopt it now.
- K2b's "+700 holes" was seed 0 only (seed 1: +187); holes grow over the loop in most runs.

**Recommendation (open, user decides):** keep K2b. The remaining loop-specific test is option 4 (budget + visited), see below.

**How to read them:**
- K1 up but K4 - K1 at about K2b's +0.52: a general gain, not a loop gain.
- K4 - K1 clearly larger with K1 within ±0.3: a loop gain. Confirm with flips: K2->3 and K3->4 should fix clearly
  more pixels than they break (K2b: 621 / 594 and 352 / 366 ppm).
- `unc.py`: does the uncertain set still overlap 79-95% between steps?
- Win condition: score >= K2b (59.74), clearly larger K4 - K1, all 12 checks passing.

## Scaling up the CNN (note, 2026-12-03)

We will likely grow the image CNN later. If the runs above show that conditioning helps:
- **Use SPADE, not concat.** Concat enters only at layer 1; in a deep CNN, especially with normalization, its
  information fades (SPADE paper: masks fed as input get washed out by normalization). SPADE re-injects the loop state at
  every layer and works per resolution if the CNN downsamples.
- **Parameters are not the limit.** Base CNN grows with C^2, concat with C, SPADE with C*L, so SPADE's overhead
  shrinks (2x now, ~0.6x at C=64/L=5, ~0.3x at C=128/L=6). The CNN is outside the 5M core cap (total 4.03M of 10M).
- **Activation memory is the limit:** full resolution x 4 steps x batch 8 x 512^2, all kept for backprop. SPADE's
  gamma/beta maps roughly double the CNN's activations (current peak 18 GiB on an 80 GB A100).
- **Conditioned CNNs must rerun every step** (their input changes), so a big conditioned CNN costs 4x, not 1x.
- **Plan:** a large image-only trunk + SPADE on its last one or two layers (or a small SPADE-conditioned CNN on top),
  gamma/beta computed at 1/4 resolution and upsampled (where z lives), 1x1 gamma/beta convs if needed. FiLM found one
  modulated layer nearly enough. Caching the unconditioned trunk across `step()` calls would make it 1x, but is
  fragile under the staff interface (step only receives features, state, y).

## To revisit: option 4 (glimpses + visited)

The only option built to change the loop. Not started: biggest build (top-k patch gather and scatter, a deeper CNN
on crops, a visited z channel, 1024-px inference memory). Revisit after the option 1 / 2 results:
- if 2 beats 1 on K4 - K1: the steering signal matters; 4 can reuse the SPADE trunk on its crops;
- if neither moves K4 - K1: 4 is the remaining loop-specific test (with K7 placement B and z4).

## Ablation: where does the image CNN help? (launched 2026-12-04, fold 0, 40 epochs, on K2b, 2 seeds)

**Motivation.** On K2b, the CNN's edge map E (24 ch, full resolution, the same at every step since `image.cond=none`)
reaches the model by two paths: (a) average-pooled per 16x16 patch into `tok_x`, so the core sees it, and (b) at full
resolution into the dense head. The only no-CNN number (attempt10, -1.47) is from an older recipe. These runs measure
each path on today's recipe.

**Change.** `image.to_tokens` and `image.to_head` in `ImageConfig` (both default true, so old checkpoints load
unchanged). When one is off, the tokenizer or the head is built without the 24 E channels and gets `edges=None`.
Both off with `image.use=true` is rejected (use `image.use=false`). `point.use` needs `to_head`. Tests:
`tests/test_image_routing.py`.

**Expected.** If both partial runs are about K2b, the paths are redundant. If one partial run is near no-CNN,
the gain lives in the other path. Removing the head path should mainly cost BIoU, because the core only ever sees E
pooled to 16x16.

Flags: K2b + `--set ...`. Diagnostics held on each: seams and flips (both seeds), unc (s0).

| Run | `--set` | Train jobs (s0 / s1) | Result |
|---|---|---|---|
| `b0-notok` | `image.to_tokens=false` | 9093196 / 9093200 | score 59.15, -0.59 vs K2b |
| `b0-nohead` | `image.to_head=false` | 9093203 / 9093207 | score 58.61, -1.13 vs K2b |
| `b0-noimg` | `image.use=false` | 9093210 / 9093214 | score 58.79, -0.95 vs K2b |

### Results (2026-12-05, epoch 40, ordinary set unless stated)

| Run (seed 0 / 1) | K1 | K4 | K4 - K1 | Stress K4 | Score | BIoU K4 | Holes K1 -> K4 |
|---|---|---|---|---|---|---|---|
| K2b (E to both) | 59.42 / 59.53 | 59.94 / 60.04 | +0.52 / +0.51 | 59.32 / 59.40 | **59.70 / 59.77** | 16.20 / 16.24 | 915 -> 1,637 / 824 -> 1,011 |
| notok (E to head only) | 59.19 / 59.23 | 59.42 / 59.16 | +0.23 / -0.06 | 58.84 / 58.52 | 59.25 / 59.05 | 16.16 / 15.55 | 1,085 -> 1,637 / 1,235 -> 2,058 |
| nohead (E to tokens only) | 58.69 / 58.50 | 58.95 / 58.64 | +0.25 / +0.14 | 58.12 / 57.93 | 58.73 / 58.48 | 14.39 / 14.14 | 1,217 -> 1,868 / 1,180 -> 1,919 |
| noimg (no CNN) | 58.24 / 58.83 | 58.47 / 59.42 | +0.23 / +0.59 | 58.14 / 59.08 | 58.36 / 59.21 | 13.93 / 14.12 | 1,079 -> 2,541 / 613 -> 1,245 |

2-seed means (K1 / K4 / K4 - K1 / score / BIoU K4): K2b 59.48 / 59.99 / +0.52 / 59.74 / 16.22; notok 59.21 / 59.29 /
+0.09 / 59.15 / 15.86; nohead 58.60 / 58.80 / +0.20 / 58.61 / 14.27; noimg 58.54 / 58.95 / +0.41 / 58.79 / 14.03.

Flips, net fixed - broken (ppm): K2b s0 +2728 / +214 / +27 / -14 / -116 (K0->1, 1->2, 2->3, 3->4, 4->6);
notok s0 / s1 +2409 / +100 / +24 / -17 / -20 and +2026 / +40 / +14 / -7 / -26; nohead s1 +1583 / +62 / -7 / +7 / -50;
noimg s0 / s1 +1510 / +91 / +14 / -38 / -16 and +2137 / +359 / +20 / +5 / -65. `unc.py` (s0, K4): errors 1.85% K2b,
1.90% notok, 1.95% nohead; confidently wrong 35% / 39% / 35%. (nohead s0 flips and noimg s0 unc first hit a Blackwell
node; rerun as jobs 9111928 / 9111930.)

**Reading.**
- **The dense-head path carries most of the CNN's value.** Without it (nohead) the model is no better than with no
  CNN at all (58.61 vs 58.79, within seed noise), and BIoU falls about 2 points (16.2 -> 14.3), as expected: the core
  only sees E pooled to 16x16.
- **The token path alone adds nothing** (nohead vs noimg), **but removing it from K2b still costs about 0.6**, mostly at
  K2-K4: K4 - K1 drops from +0.52 to +0.09 and the K1->2 flips fall from +214 to +100 / +40 ppm. So the core seeing the
  image seems to help the later steps use the head's edges. This is the weakest finding: noimg keeps +0.41 with a large
  seed spread (score 58.36 / 59.21), so treat the loop-gain part as a hint.
- Keep both paths (K2b as is). For a bigger CNN ([Scaling up the CNN](#scaling-up-the-cnn-note-2026-12-03)), spend the
  extra capacity on the full-resolution head path first.
