# Training curves: attempt11-k2b-t2-vitl-e80-s1, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 58.1 | 61.6 | 62.1 | 62.2 |
| IoU | 66.5 | 69.2 | 69.7 | 69.7 |
| clDice | 74.8 | 78.3 | 78.8 | 78.8 |
| Boundary IoU | 12 | 17.6 | 18.2 | 18.4 |
| Loss | 0.258 | 0.205 | 0.2 | 0.199 |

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
| Loss | 0.162 | 0.152 | 0.148 | 0.147 | 0.146 | 0.145 | 0.144 | 0.144 |
| Mean abs dy | 5.117 | 2.413 | 1.52 | 1.038 | 0.766 | 0.616 | 0.53 | 0.477 |
| Mean abs dz | 0.456 | 0.218 | 0.149 | 0.113 | 0.084 | 0.061 | 0.046 | 0.035 |
| Gate u | 0.432 | 0.439 | 0.419 | 0.395 | 0.378 | 0.365 | 0.356 | 0.349 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 66.4 | 66.3 | 65.3 | 64.4 |
