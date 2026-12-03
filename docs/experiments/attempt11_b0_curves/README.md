# Training curves: attempt11 B0 (d025 seed 1), fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 40. Best K=4 quality: epoch 40.

| Epoch 40 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 59.5 | 59.7 | 59.6 |
| IoU | 63.8 | 67 | 67.1 | 67 |
| clDice | 72.4 | 76.2 | 76.4 | 76.1 |
| Boundary IoU | 10.1 | 15.7 | 16.1 | 16.3 |
| Loss | 0.267 | 0.219 | 0.216 | 0.215 |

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
| Loss | 0.181 | 0.175 | 0.173 | 0.172 | 0.172 | 0.172 | 0.173 | 0.174 |
| Mean abs dy | 2.558 | 0.937 | 0.699 | 0.507 | 0.423 | 0.405 | 0.387 | 0.369 |
| Mean abs dz | 0.366 | 0.203 | 0.128 | 0.093 | 0.08 | 0.062 | 0.049 | 0.041 |
| Gate u | 0.498 | 0.509 | 0.5 | 0.489 | 0.476 | 0.464 | 0.455 | 0.449 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 64.7 | 63.2 | 63.4 | 62.9 |
