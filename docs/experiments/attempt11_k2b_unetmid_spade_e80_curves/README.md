# Training curves: attempt11-k2b-unetmid-spade-e80, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.9 | 61.5 | 61.7 |
| IoU | 63.8 | 68.4 | 69 | 69.2 |
| clDice | 72.4 | 77.7 | 78.4 | 78.5 |
| Boundary IoU | 10.1 | 16.9 | 17.5 | 17.7 |
| Loss | 0.267 | 0.215 | 0.21 | 0.208 |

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
| Loss | 0.167 | 0.157 | 0.154 | 0.152 | 0.151 | 0.151 | 0.15 | 0.15 |
| Mean abs dy | 3.958 | 1.796 | 1.139 | 0.828 | 0.675 | 0.621 | 0.591 | 0.569 |
| Mean abs dz | 0.369 | 0.169 | 0.109 | 0.086 | 0.065 | 0.049 | 0.038 | 0.03 |
| Gate u | 0.494 | 0.44 | 0.423 | 0.411 | 0.405 | 0.401 | 0.401 | 0.402 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 67.2 | 66.3 | 65.4 | 63 |
