# Training curves: attempt11-k2b-e80-s1, fold 0 (epoch 80)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 70.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.2 | 60.9 | 61.1 |
| IoU | 63.8 | 67.6 | 68.1 | 68.3 |
| clDice | 72.4 | 76.8 | 77.5 | 77.9 |
| Boundary IoU | 10.1 | 16.9 | 17.7 | 18 |
| Loss | 0.267 | 0.216 | 0.209 | 0.207 |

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
| Loss | 0.161 | 0.145 | 0.142 | 0.139 | 0.138 | 0.136 | 0.136 | 0.135 |
| Mean abs dy | 3.447 | 2.189 | 1.32 | 1.042 | 0.921 | 0.855 | 0.817 | 0.794 |
| Mean abs dz | 0.367 | 0.197 | 0.132 | 0.096 | 0.069 | 0.051 | 0.041 | 0.034 |
| Gate u | 0.435 | 0.464 | 0.462 | 0.458 | 0.455 | 0.453 | 0.452 | 0.45 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.1 | 64.9 | 62.7 | 62.9 |
