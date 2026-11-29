# clDice rewards 1-pixel holes inside roads

Found 2026-11-26 on fold 0. This affects every refiner trained with soft clDice in the loss
(attempt10 and attempt11), and the course's clDice metric as well.

## The issue

Masks that differ **only** by tiny enclosed holes inside a road get a much higher clDice, and therefore a higher
quality score. Example on fold 0, urban/3663 (attempt11 prediction). Panels: image, our mask with its
pinholes, and the same mask with the holes filled:

![urban/3663: image, mask with pinholes, holes filled](cldice_pinholes/urban_3663_zoom.png)

| urban/3663 | Quality | clDice | Skeleton precision | IoU | BIoU |
|---|---|---|---|---|---|
| With 642 one-pixel holes | **67.31** | 91.49 | 84.77 | 78.56 | 2.89 |
| Holes filled (642 pixels changed) | 59.29 | 62.12 | 45.05 | 79.03 | 5.71 |

Filling the holes makes the mask more correct: IoU and BIoU go up. Quality still drops 8 points, all through
clDice. The course's `evaluate.py` gives the same result (0.609 vs 0.512 on the example images).

## Why

clDice compares skeletons. Zhang thinning has to keep a loop around every hole. Those loops lie inside
the true road, so they count as precise skeleton, and skeleton precision (T_prec) goes up. Soft clDice in
the loss behaves the same way, so the model learns to make holes:

- **Loss:** filling the holes makes the soft clDice loss 24% worse (soft T_prec 0.79 -> 0.64, skeleton
  mass -77%). BCE, Dice, soft IoU and soft BIoU all improve. The total training loss is 2.6% *lower* with
  the holes.
- **Models:** every clDice-trained run makes 120k-190k holes on the 839 fold-0 images. They are 1-px diagonal
  pairs at 2-4 fixed positions in each 16-px patch block. H0 alone makes 41. The BCE-only run
  (`fdzeolla-attempt11-bce`) makes about 1.2k, scattered.

## How much it inflates our numbers

On all 839 fold-0 images (attempt11, K=4), filling holes of up to 4 px:

| | Quality | clDice | BIoU |
|---|---|---|---|
| As predicted | 60.28 | 81.31 | 12.73 |
| Holes filled | 59.61 | 76.62 | 15.85 |

- Past clDice numbers (attempt10 82.7, attempt11 ~81) are partly this artifact.
- With holes filled, the clDice loss buys only about 1.2 clDice points of real connectivity over BCE-only
  (76.6 vs 75.4 on the same 839 images), not the ~6-point gap the raw numbers suggest (81.3 vs 75.4).
- The "grid seams" in `attempt10_patch_seams.md` were mostly these holes (see the note at the top of that file).

## Course staff response (2026-11-29)

We reported this on Piazza with the urban/3663 example. The TA's reply:
- The metric stays as it is. The fold-wide effect (about 0.7 quality) is smaller than the gaps between teams.
- The labels themselves sometimes contain holes, so a filled mask is not always the correct one.
- clDice should not be a strong part of the loss. It favours thin roads, and overlap losses are not
  distance-aware: a prediction 1 px from the centre line and one 100 px away get similar gradients.
  Non-differentiable rewards (e.g. reinforcement learning) are another option.

How this fits our runs:
- The holes add about 0.7 quality under the official score. So there is no leaderboard reason to remove them.
  They matter because they distort clDice and BIoU comparisons between our runs.
- Label noise: the fold-0 labels do have tiny holes, but few. 582 holes of <= 64 px (560 of <= 4 px) in 67 of
  839 tiles, scattered across positions in the 16-px block (top position 1.3%, uniform 0.4%). clDice-trained
  predictions on the same tiles have 124k-192k, about 25% of them at each of 2-4 fixed block positions:
  200-340x the labels. BCE-only has 1.2k, about 2x the labels. (All 4,191 labelled tiles: 2,874 holes in
  342 tiles. Job 9019199, `code/fdzeolla/diag/label_holes.py`.)
- clDice in the loss costs IoU and BIoU (attempt11 C: IoU 66.7, BIoU 12.7; BCE-only: 67.5, 15.2). With holes
  filled, its quality is about level with BCE-only (59.6 vs 59.4). Unlike the TA's explanation, our clDice
  runs do not predict thinner roads: they miss *less* road (about 19% vs 23.5% of road pixels). The damage
  comes from the holes.

## What we do about it

- Report clDice on hole-filled masks next to the course score when we compare runs.
- Planned: drop clDice and nothing else (`--cldice-weight 0`, Dice and edge x4 kept), 2 seeds. The BCE-only run
  also turned off Dice and the edge weight, so it does not isolate clDice.
- Only if that run shows clDice adds something: a recall-only skeleton loss (`1 - T_sens`). Holes cannot game
  it because it never scores the predicted skeleton (similar to Skeleton Recall Loss, Kirchhoff et al., 2024).
  This replaces the hole-proof clDice idea (`recall` / `closed` modes) from before the reply.
- Reinforcement learning on the course score: low priority. It is high-variance and costly through the K-step loop.

## Evidence (SCC, team folder)

- `runs/eval/pinhole_example/`: masks with and without holes, `README.md`, and `evaluate.py` outputs
  (job 8984905, `code/fdzeolla/diag/pinhole_example.py`).
- `runs/logs/holeloss4_a11C.8963191.log`: loss terms and metrics with and without holes (`hole_loss_test.py`).
- `runs/logs/holes_a10*.log`, `seams_a11*.log`: hole counts and positions per run (`seams.py`).
- `code/fdzeolla/deep_learning_bu_project/project_a/cli/logs/label_holes.9019199.log`: tiny holes in the labels.
