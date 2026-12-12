# Training curves: attempt11-k2b-t2-e80-s1, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.6 | 61.1 | 61.2 |
| IoU | 63.8 | 68.1 | 68.4 | 68.5 |
| clDice | 72.4 | 77.2 | 77.9 | 78.1 |
| Boundary IoU | 10.1 | 16.8 | 17.5 | 17.7 |
| Loss | 0.267 | 0.216 | 0.214 | 0.213 |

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
| Loss | 0.169 | 0.164 | 0.163 | 0.162 | 0.162 | 0.161 | 0.161 | 0.161 |
| Mean abs dy | 3.905 | 1.316 | 0.679 | 0.308 | 0.206 | 0.156 | 0.135 | 0.12 |
| Mean abs dz | 0.457 | 0.26 | 0.143 | 0.098 | 0.075 | 0.058 | 0.045 | 0.036 |
| Gate u | 0.527 | 0.476 | 0.411 | 0.365 | 0.345 | 0.333 | 0.325 | 0.32 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 67.1 | 67.1 | 65.5 | 61.3 |
