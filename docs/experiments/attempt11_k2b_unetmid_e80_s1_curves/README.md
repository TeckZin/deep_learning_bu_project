# Training curves: attempt11-k2b-unetmid-e80-s1, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.8 | 61.4 | 61.6 |
| IoU | 63.8 | 68.5 | 69 | 69.2 |
| clDice | 72.4 | 77.3 | 78.1 | 78.1 |
| Boundary IoU | 10.1 | 16.8 | 17.5 | 17.7 |
| Loss | 0.267 | 0.216 | 0.213 | 0.212 |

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
| Loss | 0.173 | 0.166 | 0.163 | 0.161 | 0.16 | 0.158 | 0.156 | 0.153 |
| Mean abs dy | 2.83 | 1.857 | 1.017 | 0.685 | 0.601 | 0.603 | 0.626 | 0.667 |
| Mean abs dz | 0.49 | 0.24 | 0.156 | 0.113 | 0.083 | 0.064 | 0.051 | 0.042 |
| Gate u | 0.486 | 0.501 | 0.459 | 0.443 | 0.435 | 0.431 | 0.43 | 0.43 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.7 | 65 | 64.6 | 62.7 |
