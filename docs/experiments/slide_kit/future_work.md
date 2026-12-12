# Future work slides

Six items. Suggested layout: **3 slides × 2 items**, grouped by question:

| Slide | Title | Items |
|---|---|---|
| FW1 | Understanding the loop | 1. Attention in the Refiner core · 2. Training past K = 6 |
| FW2 | How sure are we? | 3. More seeds, more folds · 4. Loss function selection |
| FW3 | Building it better | 5. Efficient inference · 6. Other CNNs and conditioning |

Or keep it to one slide: use the **Slide text** lines only.

Numbers: presented model C, fold 0, final-epoch EMA. Sources: [README](README.md) sections 6, 7b, P, P2; latency from `project_a/cli/weights/ksweep/*/ksweep.json`.

---

## 1. Analyzing the attention in our Refiner core

- **Slide text:** What does each loop step attend to? Does attention move to uncertain areas and road gaps as K grows?
- **Why:** we showed that the loop works (K4−K1 +1.06; z reset −3.26 / −2.33). We never looked at how it works. The core is 4 self-attention layers over 4096 patch tokens (64×64 grid, 2D RoPE).
- **What we'd do:** save attention maps per layer and per step for selected tiles (e.g. urban/2064, rural/672):
  - attention entropy and attention distance per step (local vs long-range);
  - attention from uncertain patches (high 4p(1−p)) vs confident ones;
  - whether a broken road segment attends to its other end (connectivity).
- **Expect / measure:** later steps attend more to uncertain or broken patches. If attention is the same at every step, the loop gain comes from the CNN and z, not the core.

## 2. Extend training past K = 6

- **Slide text:** The loop holds up to K8 but stops improving after K4. Train with more steps, or let each tile choose when to stop.
- **Why:** T2 trains 6 steps (weights 1, 1, 0.4, 2, 0.3, 0.3). C stays flat after K4 (K8−K4 −0.06 / −0.06), and K3→K4 is already small (+0.12 / +0.03). Without T2, models drift (U-Net SPADE −0.54 / −0.15 by K8).
- **What we'd do:** train with 8–12 steps and more weight on the late steps; try adaptive halting (stop when |dy| is small or per tile, as in ACT / PonderNet).
- **Expect / measure:** a positive K4→K8 gain, or the same score with fewer steps on average (less compute per tile).

## 3. More seeds, more folds

- **Slide text:** Because of compute and time limits, we iterated on ideas and architectures instead of testing one model across more than 2 seeds or more than 1 train / validation split.
- **Why:** seed spread is ±0.3–0.4. C, imglr3 and U-Net SPADE are within 0.05 (61.25 / 61.25 / 61.20). T2's step weights were picked on fold 0, so they are slightly optimistic.
- **What we'd do:** 5 seeds × k folds for the final candidates, with bootstrap confidence intervals (per-tile `counts.npz` already saved by the K-sweep).
- **Expect / measure:** whether the stacked model really ties or beats imglr3, and which components hold up (most of T2's gain came from seed 0).

## 4. Loss function selection

- **Slide text:** We chose the loss from intuition, the structure of the quality score, and evidence that clDice could be gamed with holes.
- **Why:** soft clDice taught 1-px holes (123,741 holes at K1 vs 1,109 without it). Dropping it cost clDice (−5 points) and gained BIoU (+3.5). Two settings changed together (clDice 0.2 → 0, Dice 1.0 → 0.25), and the step loss weights were set by hand.
- **What we'd do:** a proper sweep over BCE edge weight, Dice and clDice weights; topology losses that can't be gamed with holes (e.g. a skeleton loss on a hole-filled mask, persistent-homology loss); a loss that matches the score's K1 / K2 / K4 weights.
- **Expect / measure:** get clDice back without the holes. Hole count per tile becomes a standard metric next to the score.

## 5. Efficient inference

- **Slide text:** Each loop step costs about 5× the first prediction. Make the steps cheaper.
- **Why (measured):**
  - C: H0 8 ms, then ~43 ms per loop step → K4 179 ms per tile; peak memory 1.4 GiB at K8. 4.29M core params.
  - imglr3: ~51 ms per step. ViT-L: ~25 ms per step after a 55 ms encoder. Runs may be on different GPU types, so compare within a model.
  - Cost grows linearly with K, and steps after K4 add nothing.
- **What we'd do:** profile the step (attention over 4096 tokens vs the full-res CNN); FlashAttention / bf16 / `torch.compile`; reuse unchanged parts across steps (e.g. only recompute where the mask changed); early stopping per tile (item 2); distill K4 into fewer steps.
- **Expect / measure:** same K4 score in a fraction of the time. Report a score vs time curve, not only score vs K.

## 6. Try different CNN architectures and conditioning methods

- **Slide text:** The CNN matters most (−0.6 to −1.1 without it), and conditioning it on the loop state keeps it in the loop. We tried only a few designs.
- **Why:** we tried a flat CNN (concat / SPADE), a U-Net, and U-Net + SPADE. In C, freezing the CNN's state costs −2.20 / −1.58 at K4. Stacking SPADE with T2 and lr ×3 did not add up (61.25 vs 61.20).
  - Never built: cross-attention from tokens to CNN features, FiLM / adaLN conditioning, a pretrained CNN backbone.
- **What we'd do:** compare conditioning methods (SPADE, FiLM, adaLN-Zero, cross-attention, gating) at matched parameters; try stronger or pretrained full-res backbones (e.g. ConvNeXt, HRNet); pretrain the image trunk alone, since it starts with little gradient.
- **Expect / measure:** a CNN that changes more per step and gives later steps new information, so K2→K4 gains go up (currently +0.33).
