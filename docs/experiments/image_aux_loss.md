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
