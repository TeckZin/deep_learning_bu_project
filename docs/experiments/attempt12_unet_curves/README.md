# Training curves: attempt12-unet, fold 0 (epoch 40)

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 40. Best K=4 quality: epoch 30.

| Epoch 40 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 58.4 | 58.7 | 58.7 |
| IoU | 63.8 | 66.1 | 66.3 | 66.4 |
| clDice | 72.4 | 74.6 | 74.8 | 74.8 |
| Boundary IoU | 10.1 | 14.8 | 15.3 | 15.4 |
| Loss | 0.267 | 0.227 | 0.224 | 0.224 |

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
| Loss | 0.191 | 0.189 | 0.188 | 0.188 | 0.189 | 0.189 | 0.189 | 0.189 |
| Mean abs dy | 3.199 | 1.05 | 0.688 | 0.152 | 0.023 | 0.057 | 0.073 | 0.048 |
| Mean abs dz | 0.471 | 0.266 | 0.229 | 0.199 | 0.145 | 0.087 | 0.064 | 0.043 |
| Gate u | 0.561 | 0.519 | 0.475 | 0.375 | 0.33 | 0.337 | 0.343 | 0.338 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 61.5 | 61.5 | 57.4 | 55.8 |
