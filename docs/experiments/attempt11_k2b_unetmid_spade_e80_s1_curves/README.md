# Training curves: attempt11-k2b-unetmid-spade-e80-s1, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.3 | 60.9 | 61.3 |
| IoU | 63.8 | 67.9 | 68.3 | 68.6 |
| clDice | 72.4 | 76.9 | 77.7 | 78.1 |
| Boundary IoU | 10.1 | 16.5 | 17.3 | 17.7 |
| Loss | 0.267 | 0.217 | 0.214 | 0.212 |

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

Loop diagnostics at epoch 80:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.178 | 0.174 | 0.173 | 0.172 | 0.171 | 0.171 | 0.172 | 0.174 |
| Mean abs dy | 4.976 | 1.435 | 0.936 | 0.836 | 0.88 | 0.882 | 0.879 | 0.876 |
| Mean abs dz | 0.351 | 0.222 | 0.134 | 0.081 | 0.057 | 0.045 | 0.037 | 0.031 |
| Gate u | 0.447 | 0.454 | 0.449 | 0.437 | 0.435 | 0.435 | 0.436 | 0.437 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.1 | 63.7 | 63.9 | 63.3 |
