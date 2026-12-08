# Training curves: attempt11-k2b-t2-e80-s1, fold 0 (epoch 69)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 60. Best K=4 quality: epoch 60.

| Epoch 60 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 59.9 | 60.8 | 61 |
| IoU | 63.8 | 67.6 | 68.3 | 68.5 |
| clDice | 72.4 | 76 | 77.3 | 77.6 |
| Boundary IoU | 10.1 | 16.3 | 17 | 17.3 |
| Loss | 0.267 | 0.216 | 0.212 | 0.211 |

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

Loop diagnostics at epoch 60:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.175 | 0.171 | 0.17 | 0.169 | 0.168 | 0.168 | 0.168 | 0.167 |
| Mean abs dy | 3.992 | 1.026 | 0.448 | 0.195 | 0.148 | 0.121 | 0.116 | 0.108 |
| Mean abs dz | 0.488 | 0.274 | 0.146 | 0.096 | 0.069 | 0.051 | 0.04 | 0.031 |
| Gate u | 0.547 | 0.462 | 0.389 | 0.345 | 0.332 | 0.321 | 0.318 | 0.314 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 66.5 | 66.5 | 64.6 | 60.7 |
