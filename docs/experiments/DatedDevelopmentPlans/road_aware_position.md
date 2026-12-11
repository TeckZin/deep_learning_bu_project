# Road-aware positional encoding (idea note, 2026-12-04)

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Status: idea only. No code, no runs.

## Motivation

The core uses 2D RoPE (`submission/pos.py:rope2d`, base 100). The attention score's position term depends only on
(Δrow, Δcol), so it treats every direction the same. Two patches 20 cells apart *on the same road* get the same
position prior as two patches 20 cells apart across a field. For roads, the distance that matters is roughly
**geodesic distance along the road**, not Euclidean distance. A far patch on the road's path is evidence
(it continues the line, so it helps close gaps). A far patch off the path is mostly noise.

Why this might matter for us:
- The RoPE ablation was one of the two biggest losses (attempt10), so position is doing real work.
- Our remaining errors are connectivity errors (gaps in long roads), which hurt clDice and BIoU.
- The loop already gives us a road map `y_t` at every step, so a road-aware position term can be computed
  *inside* the loop from the previous answer. That fits the TA ruling (image/answer inside `step()` is fine).

Why it might not matter:
- Content attention (QK) can already learn "attend to road-like tokens along my direction". RoPE is a soft prior,
  not a mask.
- The loop is already a form of propagation along the road: each step lets information hop along the predicted
  road. K steps × 4 layers may already approximate geodesic reach. That would show up as K1→K2→K4 gains
  (see `loop_improvement_plan.md`).

## Step 0: check whether it's relevant (cheap, do first)

SCC GPU job on the K2b checkpoint, fold 0 (not on the Mac):
1. For each query patch on a GT road, split its attention mass by key type: same connected road component vs
   off-road, binned by Euclidean distance.
2. Compare with the error map: do FN gaps sit where on-road attention to far keys is low?

If far on-road keys already get much more attention than far off-road keys, content attention is handling it and
the idea is low priority. If attention falls off with distance the same way for both, the position prior is in
the way and the options below are worth trying.

## Options (cheapest first). All add ~0 parameters (core is at 4.74M / 5M)

**A. Feature building: an orientation channel (closest to the original idea).**
Compute a per-patch road orientation from `y_t`: a structure tensor of the soft mask gives (cos 2θ, sin 2θ, coherence).
Concatenate it to the token features. The tokens then carry "my road runs at θ", and QK can learn collinearity.
Cheapest change and no attention edits. It still relies on attention learning the geometry.

**B. Oriented distance bias (anisotropic ALiBi).**
Add a bias to the attention scores: `score_ij += -λ_h · |Δ⊥_ij| · coh_i`, where Δ⊥ is the displacement i→j
projected onto the normal of i's road direction. Keys along i's road line are not penalised and keys across it are.
This is closed form, O(N²) like attention itself, and uses one λ per head. It can sit next to RoPE.
It fails on curves and junctions, which a straight-line model can't follow.

**C. Geodesic bias from `y_t` (the full version of the idea).**
Cost per patch `c = -log(p_road + ε)` from the detached `y_t`. Approximate soft geodesic reachability with k rounds
of 8-neighbour min-plus (or log-sum-exp) propagation, giving `G_ij`. Then `score_ij += -λ_h · G_ij`.
This follows curves and junctions, and its quality improves as `y_t` improves across loop steps.
Cost: an N×N map per image (N=1024 at a 512 crop, 4096 at a full tile, about 64 MB in fp32). The k propagation
rounds act on all N source maps at once, which is heavier but feasible. There are no gradients through `G`.
Risk: if `y_t` misses a gap, the bias reinforces the gap. Two mitigations: keep RoPE alongside, and floor the cost
so off-road paths are expensive but still finite.

**D. Warped / contextual positions (CoPE-style).**
Instead of a bias, move the RoPE coordinates themselves. For example, predict a small per-token offset from
`y_t`, or count "road steps" instead of grid steps. This is more elegant but hard in 2D, because there is no
natural ordering. Park it unless A–C show signal.

## Suggested order

Step 0 diagnostic → A (orientation channel) and C (geodesic bias) as two runs vs K2b, fold 0, same budget.
B is optional and only worth running if C is too slow.
Expected effect if the idea holds: higher clDice and BIoU on long and thin roads, and larger per-step loop gains
(C gets better as `y_t` improves).
