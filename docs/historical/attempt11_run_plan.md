# attempt11: run plan

> **Historical note.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../README.md) and [architecture_timeline.md](../experiments/architecture_timeline.md).


All runs on fold 0, 40 epochs, attempt11 recipe (`attempt11_design.md`). Every run changes one thing against
the same baseline, so each result is attributable; winners are combined at the end. A difference smaller
than the gap between two seeds of the same setup (round 1) is noise.

## Round 1: baseline and head choice (running, 2026-11-25)

| Run | What | Why |
|---|---|---|
| `fdzeolla-attempt11` / `-s1` | Head C (bilinear 4x4), seeds 0 / 1 | New baseline; the seed pair sets the noise threshold |
| `fdzeolla-attempt11-overlap` / `-overlap-s1` | Head D (overlapping blocks), seeds 0 / 1 | Pick the head: does D's per-token detail keep clDice while removing seams? |

Decides: the head (C or D) for everything below, the noise threshold, and whether clDice and Boundary IoU
trade off once the seams are gone (early sign at epoch 20: C has BIoU ~12 vs 9.2 for attempt10, clDice ~1.5
lower).

## Round 2: one change each against the round-1 winner (in parallel)

| Run | What | Why |
|---|---|---|
| `-bce` | BCE only (`--dice-weight 0 --edge-weight 1 --cldice-weight 0`) | Floor: what Dice + edge weight + clDice add; no new code |
| `-lossmix` | BCE + 0.2 soft clDice + 0.25 soft IoU + 0.25 edge-band soft IoU, no routing (`--dice-weight 0 --edge-weight 1 --cldice-weight 0.2 --iou-weight 0.25 --biou-weight 0.25 --log-grad-cos 50`) | Control for routing; logs the gradient cosine between the topology and pixel losses each epoch (negative = they conflict). Weights 0.25: at 1.0 the IoU terms' gradient is ~4x BCE's on the trained attempt11 model |
| `-route` / `-route-s1` | Same losses, each routed to its module group (design doc, "Ablation: loss routing") | Can clDice and Boundary IoU rise together if they stop fighting over the same weights? |
| B1 `-loop` | Off-grid damage to the y_t fed into one random later step (`--yt-aug 0.5`), and rising step weights (`--step-weights 0.512,0.64,0.8,1`, i.e. gamma 0.8) | Steps 2-4 still add almost nothing (K=1 to K=4 under +0.3 in every run so far); give later steps errors to fix and reward fixing them. (Random K per batch was dropped: it targets stability past K=4, which is already fine.) |
| B2 `-proto` (if ready) | Road prototype: similarity of every patch to the average features of what y calls road, fed to the tokens each step | Image evidence that changes with y, so each step sees something new (RAFT's lesson); targets missed thin roads and false road |

Code needed first: `--loss-routing` (soft IoU losses and `--log-grad-cos` are done); mid-loop damage (done:
`--yt-aug`); prototype module (after a check without training on H0's y0). `-bce` can start as soon as round 1
ends. If `-lossmix` shows no negative cosine after a few epochs, stop the routing runs early.

## Round 3: combine

| Run | What | Why |
|---|---|---|
| B3 / B3-s1 | Round-1 head + winning loss setup + B1 if it helped + B2 if it helped, seeds 0 / 1 | The candidate for the next submission; the loss routing groups and step weights interact, so check the combination, not just the parts |

Then: the same setup on the other folds, settle 40 vs 80 epochs, retrain on all folds, export
(`export_submission.py`), and switch `ACTIVE` if it beats attempt10 (59.86 on fold 0; leaderboard-style 59.66).

## Evaluation for every run

Validation K=0/1/2/4 + stress set (in the log and `history.csv`); `seams.py` (seams), `examples.py --share`
(where it helps and hurts), `curves.py` (training curves). Report each run against the round-1 winner in
`attempt11_results.md`.
