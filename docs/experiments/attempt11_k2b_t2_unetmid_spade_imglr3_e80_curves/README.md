# Training curves: attempt11-k2b-t2-unetmid-spade-imglr3-e80 (C), fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.6 | 61.3 | 61.7 |
| IoU | 63.8 | 68.2 | 68.6 | 69 |
| clDice | 72.4 | 77.4 | 78.2 | 78.6 |
| Boundary IoU | 10.1 | 16.8 | 17.5 | 17.8 |
| Loss | 0.267 | 0.22 | 0.217 | 0.216 |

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
| Loss | 0.176 | 0.174 | 0.173 | 0.173 | 0.172 | 0.172 | 0.172 | 0.173 |
| Mean abs dy | 2.918 | 1.357 | 0.596 | 0.295 | 0.161 | 0.096 | 0.063 | 0.045 |
| Mean abs dz | 0.273 | 0.13 | 0.093 | 0.07 | 0.054 | 0.043 | 0.035 | 0.03 |
| Gate u | 0.461 | 0.455 | 0.436 | 0.416 | 0.397 | 0.382 | 0.369 | 0.359 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.1 | 65 | 62.5 | 62 |
