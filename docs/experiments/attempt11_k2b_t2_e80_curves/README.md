# Training curves: attempt11-k2b-t2-e80, fold 0 (epoch 77)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 70. Best K=4 quality: epoch 60.

| Epoch 70 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.6 | 61.1 | 61.2 |
| IoU | 63.8 | 68.4 | 68.7 | 68.8 |
| clDice | 72.4 | 76.9 | 77.5 | 77.6 |
| Boundary IoU | 10.1 | 16.7 | 17.3 | 17.5 |
| Loss | 0.267 | 0.215 | 0.212 | 0.21 |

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

Loop diagnostics at epoch 70:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.177 | 0.173 | 0.171 | 0.17 | 0.17 | 0.169 | 0.168 | 0.168 |
| Mean abs dy | 2.491 | 1.054 | 0.406 | 0.282 | 0.272 | 0.213 | 0.233 | 0.19 |
| Mean abs dz | 0.569 | 0.254 | 0.137 | 0.09 | 0.061 | 0.049 | 0.039 | 0.036 |
| Gate u | 0.542 | 0.483 | 0.433 | 0.41 | 0.39 | 0.387 | 0.376 | 0.38 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 64.4 | 64.4 | 60.3 | 61 |
