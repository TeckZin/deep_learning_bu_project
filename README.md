# BU Deep Learning Project A: LITL Refiner

A looped refiner for road segmentation (LoveDA tiles). A frozen DINOv2 encoder and a small head H0 give a first mask y0. The refiner then runs K steps: every step reads the image features, the current mask and a carried spatial memory z, and rewrites the mask. The leaderboard scores K = 1, 2, 4 (and stress tiles at K = 4).

![LITL Refiner](docs/experiments/slide_kit/litl_refiner_architecture.png)

## Final model: C = LITL Refiner (presented, decided 2026-12-09)

C = attempt11 architecture (split tokens, spatial z at stride 4, RoPE encoder, 4 layers, full-resolution head) with a **U-Net image CNN conditioned on the loop state through SPADE**, the **T2 recursion recipe** (6 training steps, step weights 1,1,0.4,2,0.3,0.3) and **image-CNN learning rate ×3**. Encoder DINOv2 ViT-S/14, 80 epochs, final-epoch EMA weights. Core refiner 4.29M parameters.

Fold 0, final-epoch EMA, mean of 2 seeds. Score = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4.

| Model | Score | K0 (H0) | K1 | K4 | K4−K1 | IoU K4 | clDice K4 | BIoU K4 |
|---|---|---|---|---|---|---|---|---|
| **C (SPADE + T2 + imglr3), ViT-S** | **61.25** | 55.64 | 60.60 | 61.66 | +1.06 | 69.23 | 78.38 | 17.67 |
| imglr3 (reference), ViT-S | 61.25 | 55.64 | 60.56 | 61.65 | +1.09 | 69.15 | 78.38 | 17.81 |
| ViT-L + imglr3 (leaderboard entry) | 62.17 | 58.09 | 62.04 | 62.42 | +0.38 | 70.03 | 79.13 | 18.32 |
| one-step control (same params, 1 step) | 56.53 | 55.64 | 59.30 | 55.34 | −3.96 | 63.75 | 69.24 | 13.48 |

Why C: it ties the best ViT-S model on score, keeps the largest loop gain (K4−K1), and its image CNN is shown to be inside the loop: freezing the SPADE state at step 1 costs −2.20 / −1.58 at K4. The ViT-L models score higher but gain less from the loop (+0.38).

**Final leaderboard entries (2026-12-09, blind, no TTA):** C seed 0, ViT-L seed 0, ViT-L + imglr3 seed 1. The DINOv2 encoder is not packed; each Gradescope comment links the public weights. Earlier best test entry: attempt10, rank 2 at 46.16.

Full results: [k_tables.md](docs/experiments/k_tables.md) · run history: [architecture_timeline.md](docs/experiments/architecture_timeline.md) · slides and claims: [slide_kit/README.md](docs/experiments/slide_kit/README.md) · examples: [C gallery](docs/experiments/attempt11_spade_t2lr3_e80_ema_examples/README.md).

## Reproduce C

From `project_a/cli` on the SCC (H0 heads for fold 0 must exist, see [GettingStarted](docs/GettingStarted.md)):
```bash
qsub -N spade-t2lr3 jobs/train.sh attempt11 0 \
  --epochs 80 --ema-decay 0.999 --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1 \
  --set image.trunk=unet --set image.trunk_channels=16,32,48,64 --set image.cond=spade \
  --steps 6 --step-weights 1,1,0.4,2,0.3,0.3 --image-lr-mult 3 --seed 0
python export_submission.py --refiner weights/<run>/fold0/refiner_ema.safetensors --out dist/submission --zip --check val_fold0/images
```
Give each `--set` its own flag. Inference: `python infer.py --input IMAGES --output OUT` (masks for K = 0, 1, 2, 4, 6, 8); it rebuilds the model from the config stored in the checkpoint.

## Repo map

| Path | What |
|---|---|
| `project_a/cli/` | All code: `train.py`, `train_h0.py`, `infer.py`, `export_submission.py`, `submission/` (the refiner), `diag/` (analysis scripts), `tests/` |
| `project_a/cli/experiments/` | Training recipes (`attempt11.json` is C's base) |
| [docs/GettingStarted.md](docs/GettingStarted.md) | Setup, data, SCC workflow, training and packaging |
| [docs/CodeStructure.md](docs/CodeStructure.md) | File map and entry points |
| [docs/SCC.md](docs/SCC.md) | Team space layout on the SCC |
| `docs/experiments/` | Results, galleries, curves; `slide_kit/` for the presentation |
| `docs/experiments/DatedDevelopmentPlans/`, `docs/historical/` | Plans and notes kept for history (not current) |
| `project_a/attempt7_README.md` | Submission notes from the attempt7 era (historical) |

## Docs and readings
- Project handout: `project_a/handout/project_a.pdf`
- Sep 28 pitch slides: `docs/Sep28_Project_Pitch.pdf`

Core papers (handout §12):
- Universal Transformers (Dehghani et al., ICLR 2019) — https://arxiv.org/abs/1807.03819
- Less is More: Recursive Reasoning with Tiny Networks (TRM, Jolicoeur-Martineau, 2025) — https://arxiv.org/abs/2510.04871
- Recurrent Scene Parsing with Perspective Understanding in the Loop (Kong & Fowlkes, CVPR 2018) — https://arxiv.org/abs/1705.07238

Metrics and data:
- clDice (Shit et al., CVPR 2021) — https://arxiv.org/abs/2003.07311
- Boundary IoU (Cheng et al., CVPR 2021) — https://arxiv.org/abs/2103.16562
- LoveDA dataset (Wang et al., NeurIPS 2021 D&B) — https://arxiv.org/abs/2110.08733

