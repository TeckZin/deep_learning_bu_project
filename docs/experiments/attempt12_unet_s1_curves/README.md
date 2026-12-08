# Training curves: attempt12-unet-s1, fold 0 (epoch 40)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 40. Best K=4 quality: epoch 40.

| Epoch 40 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 58.8 | 59.2 | 59.2 |
| IoU | 63.8 | 66.4 | 66.8 | 66.7 |
| clDice | 72.4 | 75.2 | 75.6 | 75.5 |
| Boundary IoU | 10.1 | 15.4 | 15.9 | 15.9 |
| Loss | 0.267 | 0.222 | 0.219 | 0.218 |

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

Loop diagnostics at epoch 40:

| Step t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.186 | 0.184 | 0.183 | 0.183 | 0.183 | 0.183 | 0.183 | 0.183 |
| Mean abs dy | 2.531 | 1.801 | 1.049 | 0.529 | 0.251 | 0.115 | 0.046 | 0.02 |
| Mean abs dz | 0.396 | 0.24 | 0.237 | 0.193 | 0.149 | 0.105 | 0.081 | 0.062 |
| Gate u | 0.494 | 0.521 | 0.476 | 0.351 | 0.313 | 0.279 | 0.273 | 0.26 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 62.8 | 62.8 | 59.1 | 54.8 |
