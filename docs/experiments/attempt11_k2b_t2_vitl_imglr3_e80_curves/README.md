# Training curves: attempt11-k2b-t2-vitl-imglr3-e80, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 58.1 | 61.8 | 62.1 | 62.1 |
| IoU | 66.5 | 69.6 | 69.7 | 69.7 |
| clDice | 74.8 | 78.3 | 78.7 | 78.7 |
| Boundary IoU | 12 | 17.6 | 18.1 | 18.2 |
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
| Loss | 0.168 | 0.162 | 0.161 | 0.16 | 0.16 | 0.16 | 0.16 | 0.16 |
| Mean abs dy | 3.089 | 1.814 | 1.235 | 0.916 | 0.788 | 0.737 | 0.712 | 0.697 |
| Mean abs dz | 0.453 | 0.223 | 0.132 | 0.098 | 0.079 | 0.063 | 0.05 | 0.04 |
| Gate u | 0.499 | 0.444 | 0.395 | 0.379 | 0.371 | 0.361 | 0.35 | 0.341 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.4 | 64.8 | 63 | 62.3 |
