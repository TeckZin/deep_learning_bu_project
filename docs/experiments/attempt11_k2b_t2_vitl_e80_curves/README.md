# Training curves: attempt11-k2b-t2-vitl-e80, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 58.1 | 61.9 | 62.3 | 62.4 |
| IoU | 66.5 | 69.8 | 69.9 | 70 |
| clDice | 74.8 | 78.6 | 79.1 | 79.3 |
| Boundary IoU | 12 | 17.3 | 17.9 | 18 |
| Loss | 0.258 | 0.207 | 0.204 | 0.203 |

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
| Loss | 0.168 | 0.164 | 0.162 | 0.161 | 0.161 | 0.16 | 0.159 | 0.159 |
| Mean abs dy | 3.578 | 2.561 | 2.185 | 1.992 | 1.891 | 1.829 | 1.789 | 1.761 |
| Mean abs dz | 0.355 | 0.203 | 0.124 | 0.086 | 0.065 | 0.052 | 0.042 | 0.035 |
| Gate u | 0.425 | 0.417 | 0.41 | 0.407 | 0.406 | 0.404 | 0.403 | 0.401 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 66 | 65.8 | 64.5 | 63.3 |
