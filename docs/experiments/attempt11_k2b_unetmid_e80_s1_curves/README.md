# Training curves: attempt11-k2b-unetmid-e80-s1, fold 0 (epoch 8)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 0. Best K=4 quality: epoch 0.

| Epoch 0 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 55.6 | 55.4 | 55.1 |
| IoU | 63.8 | 63.8 | 63.8 | 63.6 |
| clDice | 72.4 | 72.3 | 71.9 | 71 |
| Boundary IoU | 10.1 | 10 | 9.947 | 9.834 |
| Loss | 0.267 | 0.267 | 0.267 | 0.267 |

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

Loop diagnostics at epoch 0:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.229 | 0.23 | 0.23 | 0.23 | 0.23 | 0.231 | 0.232 | 0.232 |
| Mean abs dy | 0.096 | 0.099 | 0.104 | 0.107 | 0.109 | 0.109 | 0.11 | 0.11 |
| Mean abs dz | 0.111 | 0.055 | 0.028 | 0.015 | 8.9e-03 | 5.3e-03 | 3.2e-03 | 1.9e-03 |
| Gate u | 0.501 | 0.5 | 0.499 | 0.499 | 0.499 | 0.498 | 0.498 | 0.498 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 53.8 | 52.9 | 53.7 | 54.2 |
