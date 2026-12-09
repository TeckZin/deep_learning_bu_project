# Training curves: attempt11-k2b-t2-unetmid-spade-imglr3-e80-s1 (C), fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 80. Best K=4 quality: epoch 80.

| Epoch 80 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 60.7 | 61.4 | 61.6 |
| IoU | 63.8 | 68.5 | 69.1 | 69.3 |
| clDice | 72.4 | 77 | 77.9 | 78 |
| Boundary IoU | 10.1 | 16.6 | 17.3 | 17.5 |
| Loss | 0.267 | 0.216 | 0.211 | 0.209 |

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
| Loss | 0.177 | 0.17 | 0.167 | 0.166 | 0.166 | 0.166 | 0.166 | 0.166 |
| Mean abs dy | 2.415 | 1.176 | 0.706 | 0.496 | 0.407 | 0.347 | 0.307 | 0.277 |
| Mean abs dz | 0.31 | 0.144 | 0.085 | 0.06 | 0.045 | 0.036 | 0.029 | 0.025 |
| Gate u | 0.455 | 0.461 | 0.447 | 0.44 | 0.433 | 0.429 | 0.425 | 0.422 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 65.5 | 65.3 | 63.5 | 60.7 |
