# Training curves: attempt11-k2b-t2-imglr3-e80, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 70.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.5 | 61.2 | 61.5 |
| IoU | 63.8 | 68.3 | 68.8 | 69.1 |
| clDice | 72.4 | 76.8 | 77.7 | 78.1 |
| Boundary IoU | 10.1 | 16.6 | 17.3 | 17.6 |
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

Loop diagnostics at epoch 80:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.169 | 0.165 | 0.164 | 0.164 | 0.164 | 0.164 | 0.163 | 0.163 |
| Mean abs dy | 3.061 | 1.911 | 0.791 | 0.356 | 0.185 | 0.11 | 0.08 | 0.067 |
| Mean abs dz | 0.418 | 0.238 | 0.146 | 0.103 | 0.076 | 0.059 | 0.046 | 0.036 |
| Gate u | 0.503 | 0.479 | 0.41 | 0.367 | 0.342 | 0.329 | 0.324 | 0.323 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.9 | 65.8 | 63.9 | 60.8 |
