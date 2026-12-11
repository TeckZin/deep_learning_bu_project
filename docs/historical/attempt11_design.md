# attempt11: design

> **Historical note.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../README.md) and [architecture_timeline.md](../experiments/architecture_timeline.md).


Status: set up 2026-11-25; trained 2026-11-25 to 12-02. **Submitted model: K2b** (2026-12-02), see
["Current recipe: B0 and K2b"](#current-recipe-b0-and-k2b) below. Results: [`attempt11_results.md`](../experiments/attempt11_results.md).
Builds on attempt10 ([`attempt10_design.md`](../experiments/attempt10_design.md), fold 0 K=4 **59.86**).

![attempt11 architecture](../experiments/slide_kit/attempt11_architecture.svg)

Module diagram of preset `attempt11` (parameter counts from the code). B0 and K2b only change the loss and the
training damage, so the diagram is the same for both.

- Architecture: preset `attempt11` in [`project_a/cli/submission/config.py`](../../project_a/cli/submission/config.py).
- Recipe: [`project_a/cli/experiments/attempt11.json`](../../project_a/cli/experiments/attempt11.json) (attempt10's recipe plus the changes below). B0 and K2b
  override its loss and damage settings with flags.
- `ACTIVE` in [`config.py`](../../project_a/cli/submission/config.py) is still `"attempt10"`. That is only the default: the K2b bundle stores its own
  architecture in its weights file.

Three architecture and training changes, all measured on fold 0 first (sections 1-3). The loss and damage
settings were then chosen by experiment (B0 and K2b):

## 1. Core: 6 layers -> 4

**Why.** Ablation runs on fold 0 (40 epochs each, K=4):

| attempt10 with... | K=4 | vs attempt10 |
|---|---|---|
| nothing changed (6 layers) | 59.86 | |
| 4 layers | 59.91 | +0.05 |
| z on the patch grid (stride 16) | 59.50 | -0.36 |
| additive position code instead of RoPE | 58.92 | -0.94 |
| no image CNN in the loop | 58.39 | -1.47 |

4 layers scores the same as 6 with a third fewer core parameters. The image CNN and RoPE matter most,
so both stay.

**Change.** `core.layers = 4`. Core 4.74M -> 3.16M parameters, total 5.67M -> 4.03M.

**Expected.** Same quality, faster training, parameter room for later additions.

## 2. Head: seam-free coarse map

**Why.** Predicted roads have breaks and tiny holes on the 16-px patch grid
([`attempt10_patch_seams.md`](../experiments/attempt10_patch_seams.md)). The head turns each token into its own 16x16 block of logits, so neighbouring
blocks step where they meet. On all 839 fold-0 images at K=4: the logit jump across block edges is 2.3x the
jump inside blocks, and there are ~172k tiny holes, 73% on block edges (23% if random; H0 alone: 41 holes).
Blurring the coarse map at inference (no retraining, [`seams.py`](../../project_a/cli/seams.py)) removes them and lifts Boundary IoU from
10.6 to 15.6, but clDice falls from 82.7 to 76.0 (quality 59.85 -> 59.02): the trained model relies on the
sharp blocks for thin-road connectivity. Training with a seam-free head should keep the edge gain without
that loss.

**Change.** `head.coarse = "bilinear"`, `head.coarse_sub = 4`: each token writes a 4x4 grid of values
(4 px apart), upsampled bilinearly over the whole map, so neighbouring tokens blend. The full-resolution
CNN (which sees the image edges) still draws the exact boundary. 62k fewer head parameters.
Alternative under test: `head.coarse = "overlap"` (each token writes an overlapping 32x32 block, blended by a
fixed tent window; +197k parameters).

**Expected.** Seams gone (jump ratio ~1, holes not concentrated on block edges); Boundary IoU clearly above
attempt10's 10.6; IoU and clDice at least as good.

**Result, revisited after the pinhole finding.**
- The seams are gone: the edge jump fell from 2.31 to 0.82 (C) and 0.70 (D).
- The holes are not gone: 124k (C) and 192k (D), against 172k for attempt10. They moved to fixed spots inside
  each block, for C at (9,10) and (10,9).
- They come from the soft clDice loss, which rewards 1-px holes ([`attempt10_patch_seams.md`](../experiments/attempt10_patch_seams.md), top note).
  The BCE-only run with head C has 1.2k.
- So the "Why" above had the wrong cause. The BIoU gain (12.7 vs 10.6) comes with fewer holes and the off-grid
  damage, so it is confounded. Quality is within seed noise of attempt10 with 4 layers (60.06 / 59.85 vs 59.91).
- We keep C as the default: same score, 62k fewer parameters, no block artifacts. The hole fix is a loss change.
- Not yet tested: shuffle vs bilinear with BCE only.

## 3. Training: y0 damage off the patch grid

**Why.** `y0_aug` (half the tiles) trains the refiner to repair a damaged H0 answer, but the damage was
always whole 16x16 cells, so the refiner learned that errors and repairs are block-shaped.

**Change.** `y0_aug_kind = "offgrid"` (`data.degrade_logits_offgrid`): blobs at random positions and sizes,
gaps cut out of true roads, thin false-road strokes off the road, and blur with a random grid offset.

**Expected.** No grid in the repairs; better recovery of broken thin roads (clDice) and fewer false roads.

## Also in the recipe

Validation every 10 epochs (was 5), and on fold 0 the stress set as well, so each run reports the
leaderboard-style score.

## Runs (fold 0, in parallel)

| Run | Command (from `project_a/cli`) | Purpose |
|---|---|---|
| `fdzeolla-attempt11` | `qsub jobs/train.sh attempt11 0 --seed 0 --run fdzeolla-attempt11` | new baseline |
| `fdzeolla-attempt11-s1` | `... --seed 1 --run fdzeolla-attempt11-s1` | run-to-run noise (differences under it are not real) |
| `fdzeolla-attempt11-overlap` | `... --seed 0 --set head.coarse=overlap --run fdzeolla-attempt11-overlap` | bilinear vs overlap head |
| `fdzeolla-attempt11-overlap-s1` | `... --seed 1 --set head.coarse=overlap --run fdzeolla-attempt11-overlap-s1` | same, second seed |

Two seeds per head, so the bilinear-vs-overlap difference can be judged against run-to-run noise for both.

The three changes land together, so this measures the package; the earlier ablations already cover the
layer count. Evaluate with [`seams.py`](../../project_a/cli/seams.py) (seams), `examples.py --share` (where it helps / hurts) and
[`curves.py`](../../project_a/cli/curves.py) (training curves).

## Current recipe: B0 and K2b

The three changes above, trained with attempt11's original loss (edge-weighted BCE + Dice + 0.2 soft clDice),
gave 60.06 / 59.85 at K=4 (2 seeds), but that model has two problems:
- **Pinholes.** Soft clDice teaches 1-px holes inside roads that raise the clDice metric (about 124k holes on
  fold 0, vs 41 for H0; [`cldice_pinholes.md`](../experiments/cldice_pinholes.md)). The TA advised against a strong clDice term.
- **An idle loop.** Step 1 does all the work; K1 -> K4 adds under +0.3.

B0 fixes the loss. K2b changes what the refiner is trained to repair. All numbers below are fold 0, 40 epochs,
2 seeds. Score = the leaderboard formula, 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4.

### B0: loss = edge-weighted BCE + 0.25 Dice, no clDice

**Why.** A loss ladder (BCE -> + Dice -> + edge weight -> + clDice) and a Dice-weight sweep showed:
- Without clDice the pinholes are gone (about 1-2k holes, near the labels' 582).
- clDice's real benefit, measured with the holes filled, is only about +0.35.
- Dice makes later steps idle: mean K1 -> K4 is +0.77 / +0.28 / +0.19 / +0.02 for Dice weight 0 / 0.25 / 0.5 / 1.
- Edge weight 4 helps (about +0.9 over plain BCE + Dice).
- Dice 0.25 was the best trade-off: highest quality, calibrated at the 0.5 threshold, no pinholes.

**Change.** `--dice-weight 0.25 --cldice-weight 0` (edge weight 4 stays from the recipe).

**Result.** Score 59.47, K=4 59.63, K1 -> K4 +0.28, BIoU about 16 (attempt10: 10.6). Slightly below the raw
clDice model, but its clDice is real. Runs `fdzeolla-attempt11-d025` / `-s1`.

### K2b: B0 + damage of random strength

**Why.** During training, half the batches feed the refiner a damaged H0 answer (off-grid blobs, gaps,
false strokes, blur; section 3), always at full strength. So the refiner only practises on badly broken or
untouched inputs, while later steps receive inputs that are already nearly right. Training on damage of every
strength should make `step()` a general "make this mask a bit better" operator (prior work: SegRefiner,
Cold Diffusion, CascadePSP's perturbed masks).

**Change.** `--damage-strength 0.25,1`: each damaged tile becomes `y + s * (damaged - y)`, with
`s ~ U(0.25, 1)` per tile. Training only; inference and the architecture are unchanged.

Command (from `project_a/cli`):
`qsub jobs/train.sh attempt11 0 --seed 1 --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1 --run fdzeolla-attempt11-b0-k2str-s1`

**Result.** The only clear win among the one-change runs on B0 ([`attempt11_results.md`](../experiments/attempt11_results.md)): score 59.74 (+0.27
over B0), K=4 59.99, K1 unchanged, K1 -> K4 +0.52. Both seeds beat both B0 seeds. Seed 1 (score 59.77) is
the submitted bundle (`submissions/attempt11_k2b_fold0`). Fold 0, seed 1:

| | K=0 (H0) | K=1 | K=2 | K=4 | Stress K=4 |
|---|---|---|---|---|---|
| Quality | 55.64 | 59.53 | 59.85 | 60.04 | 59.40 |
| IoU | 63.82 | 67.10 | 67.40 | 67.56 | |
| clDice | 72.40 | 76.24 | 76.44 | 76.71 | |
| BIoU | 10.06 | 15.55 | 16.08 | 16.24 | |

Compared with attempt10 (K=4 59.86): about the same quality, but made differently. IoU +1.7 and BIoU +5.7,
clDice -6.0 (attempt10's clDice was inflated by pinholes). Weak spots, from the examples
([`attempt11_k2b_cap2_b0_compare/`](../experiments/attempt11_k2b_cap2_b0_compare/README.md)): K2b removes road more readily than B0, which helps on near-empty images and
hurts on thin real roads. Later steps still add little (+0.5).

## Ablation: loss routing REVISIT LATER

Status 2026-12-03: tabled. It was proposed before the pinhole finding, which explained most of the clDice vs
Boundary IoU conflict that motivated it. B0 removed clDice from the loss instead.

Status: proposed 2026-11-25, not implemented. Runs on top of the attempt11 baseline.

**Hypothesis.** The topology and edge losses fight over the same weights. In attempt7, clDice rose to
71.2 while Boundary IoU fell to 4.78. If each specialized loss updates only the module built for that
job, while a shared BCE keeps every module aimed at the same mask, both metrics can rise together.

**Losses and groups** (all terms use the valid-pixel mask and the per-step weights `w_t`; prefixes are
`SpatialRefiner` attributes):

| Loss | Definition | Updates |
|---|---|---|
| `L_base` | plain BCE (`edge_weight = 1`) | every weight |
| `L_topo` | 0.2 * soft clDice | topology group: `core.*`, `head.norm/proj/ctx` (long-range context, the coarse map) |
| `L_pix` | soft IoU + 0.5 * soft Boundary IoU (metric's band: mask minus three 3x3 erosions) | pixel group: `image.*`, `head.stack`, `head.dy_out` (full-res convs that draw boundaries) |

`tok.*`, `init.*` and `head.z_out` feed both paths, so they get all three losses. Soft IoU replaces Dice,
and soft Boundary IoU replaces `edge_weight = 4`. Routing only decides which weights a loss updates. The IoU
gradient still reaches `image.*` through the core, but it doesn't change the core's weights.

**Implementation.** `--loss-routing` in [`train.py`](../../project_a/cli/train.py): one forward pass, then one `autograd.grad` per group
(`retain_graph=True`). Write the results into `p.grad`, clip together at 1.0, take one AdamW step.
[`losses.py`](../../project_a/cli/losses.py) gains `soft_iou_loss` / `soft_biou_loss`. Optional `--route-leak a` gives each group `a` times
the losses routed away from it (`a = 1` means no routing). Cost: about 3 backward passes per iteration,
same memory. Log the cosine between the `L_topo` and `L_pix` gradients on the shared group, to measure
the conflict.

**Runs** (fold 0, attempt11 recipe):

| Run | Losses | Routing |
|---|---|---|
| `fdzeolla-attempt11-bce` | `L_base` only (BCE) | off (floor) |
| `fdzeolla-attempt11` | attempt11 | off (baseline) |
| `fdzeolla-attempt11-lossmix` | `L_base + L_topo + L_pix` | off (control) |
| `fdzeolla-attempt11-route` / `-route-s1` | same | on, seeds 0 / 1 |

The BCE run needs no new code (flags override the recipe):
`qsub jobs/train.sh attempt11 0 --seed 0 --dice-weight 0 --edge-weight 1 --cldice-weight 0 --run fdzeolla-attempt11-bce`.
`lossmix` (implemented 2026-11-25: `--iou-weight`, `--biou-weight` in [`train.py`](../../project_a/cli/train.py), `soft_iou_loss` /
`soft_biou_loss` in [`losses.py`](../../project_a/cli/losses.py)):
`qsub jobs/train.sh attempt11 0 --seed 0 --edge-weight 1 --dice-weight 0 --iou-weight 1 --biou-weight 0.5 --cldice-weight 0.2 --run fdzeolla-attempt11-lossmix`.
No earlier attempt trained with BCE alone (Dice was always on), and it is the handout's starting objective.
Each step adds one thing: `bce` vs the baseline measures what Dice + edge weight + clDice add,
`lossmix` vs the baseline isolates the loss swap, and `route` vs `lossmix` isolates routing.
**Expected:** higher Boundary IoU at K=4 with clDice no lower, and a negative gradient cosine in `lossmix`.

**Risks.** Training becomes a game between modules. Thick masks raise clDice, so the core may widen
roads while the pixel group narrows them. If the loss curves oscillate, retry with `--route-leak 0.2`.
If seams return, move `head.proj` to the shared group. A gain under ~0.3 points is seed noise.
Related work: PCGrad, GradNorm, gradient routing (Cloud et al., 2024). This counts as the handout's design
ablation (`handout/project_a.tex:404`).
