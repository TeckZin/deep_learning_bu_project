# Training curves: attempt11 cap2 (b0-cap2 seed 1), fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 40. Best K=4 quality: epoch 40.

| Epoch 40 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 58.8 | 59.8 | 60 |
| IoU | 63.8 | 66.7 | 67.4 | 67.2 |
| clDice | 72.4 | 75.4 | 76.5 | 76.8 |
| Boundary IoU | 10.1 | 13.9 | 15.8 | 16.6 |
| Loss | 0.267 | 0.231 | 0.221 | 0.22 |

## Validation quality

Each K is the same refiner run for K steps. The gap between K=1 and K=4 is what steps 2-4 add.

![Validation quality](quality.svg)

## Validation metrics

The three parts of quality, H0 against K=4.

![Validation metrics](metrics.svg)

## Loss

Left: training loss after each unrolled step, with H0's loss and the loss of the augmented y0 the refiner actually receives. Right: validation loss per K.

![Loss](loss.svg)

## Optimization

Gradient norm per module (epoch mean, before clipping), share of iterations clipped, and the learning-rate schedule.

![Optimization](optim.svg)

## Loop diagnostics

Per step t on the first 50 validation tiles, run for 8 steps (past the trained K): loss after step t, mean size of the change to y and to z, and the mean GRU gate. Gray is the first validation (untrained when it is epoch 0), blue the last.

![Loop diagnostics](loop.svg)

Loop diagnostics at epoch 40:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.2 | 0.184 | 0.178 | 0.177 | 0.176 | 0.176 | 0.176 | 0.177 |
| Mean abs dy | 1.113 | 0.808 | 0.721 | 0.681 | 0.663 | 0.65 | 0.637 | 0.624 |
| Mean abs dz | 0.31 | 0.148 | 0.099 | 0.074 | 0.057 | 0.045 | 0.037 | 0.03 |
| Gate u | 0.4 | 0.416 | 0.421 | 0.425 | 0.428 | 0.432 | 0.436 | 0.439 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.7 | 65.9 | 64.5 | 60.5 |
