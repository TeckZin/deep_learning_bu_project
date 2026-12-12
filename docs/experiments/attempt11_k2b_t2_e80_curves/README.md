# Training curves: attempt11-k2b-t2-e80, fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.5 | 61.1 | 61.2 |
| IoU | 63.8 | 68.4 | 68.8 | 69 |
| clDice | 72.4 | 76.6 | 77.5 | 77.5 |
| Boundary IoU | 10.1 | 16.7 | 17.4 | 17.5 |
| Loss | 0.267 | 0.216 | 0.212 | 0.21 |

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
| Loss | 0.173 | 0.165 | 0.164 | 0.163 | 0.161 | 0.16 | 0.159 | 0.158 |
| Mean abs dy | 3.744 | 1.739 | 0.655 | 0.507 | 0.37 | 0.357 | 0.337 | 0.344 |
| Mean abs dz | 0.549 | 0.249 | 0.159 | 0.096 | 0.071 | 0.055 | 0.052 | 0.052 |
| Gate u | 0.52 | 0.486 | 0.447 | 0.418 | 0.404 | 0.395 | 0.39 | 0.388 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65 | 65 | 61.6 | 61.2 |
