# Training curves: attempt11-k2b-unetmid-e80, fold 0 (epoch 11)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 10. Best K=4 quality: epoch 10.

| Epoch 10 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 57.3 | 57.5 | 57.4 |
| IoU | 63.8 | 64.9 | 65.2 | 65 |
| clDice | 72.4 | 73.4 | 73.3 | 73.2 |
| Boundary IoU | 10.1 | 14.4 | 14.6 | 14.6 |
| Loss | 0.267 | 0.232 | 0.231 | 0.231 |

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

Loop diagnostics at epoch 10:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.199 | 0.199 | 0.198 | 0.198 | 0.199 | 0.2 | 0.201 | 0.202 |
| Mean abs dy | 1.368 | 0.344 | 0.15 | 0.128 | 0.153 | 0.157 | 0.15 | 0.145 |
| Mean abs dz | 0.457 | 0.18 | 0.104 | 0.055 | 0.03 | 0.02 | 0.013 | 9.4e-03 |
| Gate u | 0.491 | 0.491 | 0.496 | 0.496 | 0.495 | 0.494 | 0.494 | 0.493 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 60.5 | 59.9 | 46.6 | 58 |
