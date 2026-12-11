# attempt10: seams on the 16-pixel patch grid

Status: measured 2026-11-25 on local tiles, then on all 839 fold-0 images (below). Fix in attempt11
(`attempt11_design.md`, head.coarse = bilinear). Architecture: `attempt10_design.md`.

> **Revisited after the pinhole finding (2026-11-26).** The "holes on the grid" are mostly not seams.
> The soft clDice loss teaches the model 1-px holes inside roads, and those holes *raise* clDice: Zhang
> thinning loops around each hole, and the loops count as skeleton inside the true road. The holes sit at 2–4
> fixed positions per 16-px block. With the shuffle head, some of those positions are on block edges, which
> gave the 73% below. The seam-free heads remove the logit jump but not the holes. Holes on the 839 fold-0
> images, K=4:
>
> | Run | Head | Loss | Jump | Holes | On edge |
> |---|---|---|---|---|---|
> | attempt10 | shuffle | + clDice | 2.31 | 172k | 73% |
> | attempt11 | bilinear (C) | + clDice | 0.82 | 124k | 0% |
> | attempt11-overlap | overlap (D) | + clDice | 0.70 | 192k | 0% |
> | attempt11-bce | bilinear (C) | BCE only | 0.99 | 1.2k | 16% |
>
> What changes below:
> - Holes do not cost clDice. Filling them drops clDice (82.2 -> 78.2 on attempt11).
> - Fix A's clDice −6.6 / BIoU +5 is mostly the blur filling pinholes. Plain hole filling does the same (clDice
>   81.3 -> 76.6, BIoU 12.7 -> 15.9).
> - The extra misses at block edges came from 13 tiles and do not show on the full fold (19.5% at edges vs
>   20.0% at block centres).
> - The row-6 bump is attempt10's pinholes at (6,9) and (6,0).
>
> The logit jumps from the shuffle head are real, but we have measured no quality cost from them. The fix
> belongs in the loss (hole-proof clDice, or BCE only). Evidence is on the SCC in `runs/logs/`:
> `holes_a10*`, `seams_a11*`, `holeloss4_a11C` and `pinhole_ex`; examples in `runs/eval/pinhole_example/`.

## The problem in the data

The refiner's predicted roads show breaks and small holes along a regular 16-px grid, the same grid as
the encoder's 64x64 patches on a 1024 tile. We measured this on the shipped bundle
(`cli/dist/attempt10_fold0`, epoch-40 weights), using each pixel's distance to the nearest 16x16 block edge.

Fold-0 held-out tiles (only 13 are local; the 57 local training tiles show the same pattern, slightly stronger):

| | K=0 (H0 alone) | K=1 | K=4 |
|---|---|---|---|
| Jump in road logit across a block edge vs inside a block | 0.96x | 1.65x | **1.81x** |
| Small enclosed holes lying on block-edge pixels (23% if spread evenly) | none | 73% | **71%** |
| Missed road (FN / road): on the edge vs at the block centre | 24.1% vs 16.4% | 12.0% vs 7.8% | 12.7% vs 8.9% |

- Control: the true road share is flat across positions in the block (1.64%), so the labels have no grid.
- H0 has no seams (ratio about 1.0). Its slightly higher miss rate near block edges is a smooth slope
  from its coarse features. Seams appear at K=1 and grow a little by K=4.
- The cost is small in pixels (1-4 points more missed road on the 23% of pixels that touch an edge). The
  holes break road continuity, though, so the cost probably falls mostly on clDice and some on Boundary
  IoU. We haven't measured the effect on quality directly.
- Unexplained extra: missed road also rises at row 6 inside each block (about +3 points in both groups).
  That is not a block edge.

## Where it comes from in the architecture

The refiner runs `step()` K times. Every step ends in `SpatialHead` (`submission/output_heads.py`), and
its output is added to the logits: `y_{t+1} = y_t + dy`. So the head produces y_1 ... y_K, and nothing
else touches y_K after the last step. y0 comes from the separate frozen H0 head, which is why K=0 is
seam-free.

Inside `SpatialHead`:

1. **Coarse correction.** `proj = Linear(256 -> 16*16)`. Each of the 64x64 core tokens predicts its own
   16x16 block of logit changes, and `pixel_shuffle` tiles the blocks. Each block depends on one token,
   so nothing makes neighbouring blocks agree where they meet.
2. **Full-res CNN** (dilations 1, 2, 4, 8, 1) on [coarse, p, ctx, image edges E, up(z)] gives a residual
   `r` and a gate `g`.
3. **Output:** `dy = (coarse + r) * sigmoid(g + 2)`.

The coarse map is added straight into `dy` instead of only feeding the CNN. To remove the seams, the CNN
would have to learn an `r` that exactly cancels every block-edge jump. It does this only partly, so the
jumps reach the mask, a little more at each step. Most of the seams come from step 1, which has the
largest |dy|. attempt7's `PixelShuffleHead` has the same structure.

## Possible fixes

All of them change only the head, which runs at every step; the encoder, H0 and core stay as they are.

| Fix | Change | Retraining |
|---|---|---|
| **A. Blur the coarse map** | Smooth `coarse` with a fixed 16-px tent filter before adding it | None to test; a short fine-tune afterwards |
| **B. Drop coarse from the residual** | `dy = r * sigmoid(g + 2)`; coarse stays a CNN input only | Fine-tune from the current checkpoint (same parameter shapes) |
| **C. Bilinear coarse** | `proj` outputs 1 value per token (or a 4x4 sub-grid), upsampled bilinearly; the CNN draws the detail | New run (`proj` changes shape) |
| **D. Overlapping blocks** (preferred) | Each token predicts a 32x32 block placed every 16 px (2x2 overlap), weighted by a fixed tent window and summed with `F.fold`. The tent weights of overlapping blocks sum to 1, so a constant prediction gives no seam | New run; `proj` grows 65k -> 262k parameters (total about 5.87M of the 10M cap) |

Notes:
- D keeps per-token full-res detail (unlike C) and blends across edges. The fixed window matters: a
  plain learned overlap (`ConvTranspose2d`, kernel 32, stride 16) is known to give checkerboard artifacts.
- Overlapping the **token grid** instead (a token every 8 px) would mean 16,384 tokens and about 16x the
  attention cost. That does not fit our memory, and each token would still write a hard-edged block.
- Proposed as a config switch, e.g. `head.coarse = "shuffle" | "overlap"`, so attempt10 weights still load.

## Next steps

1. Run A at inference with the current weights on the same tiles. This is cheap (about 10 minutes
   locally) and shows how much quality the seams actually cost.
2. If it's worth it, implement D behind the config flag, with a unit test that a constant token output
   gives a seam-free map. Then train fold 0 and compare against attempt10 (K=4 59.86).
3. Re-measure on all 839 fold-0 images on the SCC. The 13-tile numbers above are a small sample.
4. Check whether the row-6 bump goes away with the fix or has a separate cause.

Measurement script (`project_a/cli/seams.py`, job `jobs/seams.sh`): error vs. distance to the 16-px block edge, the logit jump
across vs inside blocks, and small enclosed holes, computed from `infer.py --save-prob` outputs.

## All 839 fold-0 images, and fix A (blur at inference)

`seams.py` (job 8945085, epoch-40 weights), K=4. Blur = fixed tent filter on the coarse map, no retraining.

| | Quality | IoU | clDice | BIoU | Edge jump ratio | Tiny holes (on edge) |
|---|---|---|---|---|---|---|
| H0 (K=0) | 55.64 | 63.82 | 72.41 | 10.06 | 0.97 | 41 (5%) |
| attempt10 | 59.85 | 65.90 | 82.65 | 10.55 | 2.31 | 171,728 (73%) |
| blur 16 px, added term only | 59.02 | 66.21 | 76.01 | 15.56 | 0.95 | 145 (16%) |
| blur 16 px, also CNN input | 59.04 | 66.21 | 76.03 | 15.60 | 0.94 | 126 (18%) |
| blur 8 px | 59.04 | 66.23 | 76.04 | 15.59 | 0.92 | 144 (18%) |

- Seams are real on the full fold and larger than on the 13 local tiles (jump 2.31x, 73% of holes on edges).
- Blurring removes them and lifts BIoU by 5 points, but costs 6.6 clDice: the trained model carries thin-road
  connectivity in the sharp blocks. Blur width (8 or 16 px) makes no difference.
- Conclusion: fix it in training (fix C, bilinear coarse map, in attempt11), not after the fact.
