# Training curves: attempt11 K2b (b0-k2str seed 1), fold 0

Made by `project_a/cli/curves.py` from the run's `history.csv`. Validation runs on the whole held-out fold every few epochs (the points); training values are epoch means. Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, in percent, counted over all pixels of the fold.

Last validation: epoch 40. Best K=4 quality: epoch 40.

| Epoch 40 | K=0 (H0) | K=1 | K=2 | K=4 |
|---|---|---|---|---|
| Quality | 55.6 | 59.5 | 59.8 | 60 |
| IoU | 63.8 | 67.1 | 67.4 | 67.6 |
| clDice | 72.4 | 76.2 | 76.4 | 76.7 |
| Boundary IoU | 10.1 | 15.6 | 16.1 | 16.2 |
| Loss | 0.267 | 0.221 | 0.219 | 0.218 |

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
| Loss | 0.187 | 0.183 | 0.182 | 0.182 | 0.181 | 0.181 | 0.181 | 0.181 |
| Mean abs dy | 2.631 | 1.365 | 0.751 | 0.487 | 0.394 | 0.379 | 0.368 | 0.347 |
| Mean abs dz | 0.428 | 0.231 | 0.162 | 0.111 | 0.078 | 0.058 | 0.042 | 0.033 |
| Gate u | 0.501 | 0.492 | 0.483 | 0.478 | 0.474 | 0.471 | 0.468 | 0.466 |

Quality on the same 50 tiles:

| K=4 | K=8 | K=4, z reset every step | K=4, y0 fed back instead of y_t |
|---|---|---|---|
| 63.4 | 63 | 60.9 | 60.8 |
