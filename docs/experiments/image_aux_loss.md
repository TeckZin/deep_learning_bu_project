# Image CNN auxiliary loss (`--image-aux-weight`)

## Motivation

The image CNN starts gradient-starved: grad_image is ~0.0015 at epoch 1 vs 0.05-0.09 for tokens and head (T2).
The frozen ViT + H0 already explain most of the loss, so a random E is ignored and gets little useful signal.
`--image-lr-mult 3` only makes the steps bigger (+0.36 EMA K4, 2 seeds). The aux loss gives the CNN its own signal.

## Change

- Training-only 1x1 conv on E (25 params), loss = edge-weighted BCE vs the road mask, valid pixels only.
- `--image-aux-fade N`: weight falls linearly to 0 at epoch N, so the main objective decides late in training.
- Lives in train.py (`ImageAux`); model, checkpoints and export unchanged. Off by default. Tests: `tests/test_image_aux.py`.

## Run

T2-e80 (ViT-S, flat CNN) + `--image-aux-weight 0.2 --image-aux-fade 40`, seed 0. Compare final EMA K4 with
T2 61.29 and imglr3 61.65 (2-seed means). One seed: suggestive only.

## Result (2026-12-08): lost, dropped

- s0 final EMA K4 **60.54**, vs T2 61.31 and imglr3 61.54 at K4 on the same seed. Below both, beyond the seed spread.
- s1 (`…-imgaux-e80-s1`) was killed early, and the planned ViT-L + aux run was dropped. The code stays in `train.py`, off by default.
- Not used in C or in any leaderboard entry. Source: `runs/fdzeolla-attempt11-k2b-t2-imgaux-e80/fold0/history.csv` on the SCC (the local mirror stops at epoch 39).
