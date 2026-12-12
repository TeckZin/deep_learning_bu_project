# Training curves: attempt11-k2b-onestep-e80, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 59.3 | 58 | 55.3 |
| IoU | 63.8 | 67 | 66.1 | 63.8 |
| clDice | 72.4 | 75.6 | 73.3 | 69.1 |
| Boundary IoU | 10.1 | 15.9 | 15.1 | 13.5 |
| Loss | 0.267 | 0.223 | 0.226 | 0.24 |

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
| Loss | 0.17 | 0.158 | 0.155 | 0.159 | 0.162 | 0.166 | 0.169 | 0.171 |
| Mean abs dy | 5.874 | 3.929 | 3.167 | 2.725 | 2.454 | 2.28 | 2.169 | 2.097 |
| Mean abs dz | 0.241 | 0.129 | 0.08 | 0.052 | 0.036 | 0.025 | 0.018 | 0.013 |
| Gate u | 0.421 | 0.446 | 0.455 | 0.459 | 0.462 | 0.463 | 0.464 | 0.465 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 55.8 | 51.6 | 59.6 | 58.4 |
