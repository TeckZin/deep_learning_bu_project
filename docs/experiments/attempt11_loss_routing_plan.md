# attempt11: loss routing as configuration (implementation plan)

Status: plan, 2026-11-25, not implemented. For the ablation itself see `attempt11_design.md`.

Status: 2026-12-03, Revisit as a later step, this was formulated before the pinhole problem was discovered. This was motivated by the outperformance of clDice 

## Context
The attempt11 loss-routing ablation (`docs/experiments/attempt11_design.md`, "Ablation: loss routing")
needs four things:
- plain BCE on every weight
- soft clDice that updates only the topology group (core + coarse map)
- soft IoU and soft Boundary IoU that update only the pixel group (image CNN + full-res head convs)
- everything else shared

Today the loss is hard-coded in `losses.seg_loss(pos_weight, dice_weight, edge_weight, cldice_weight)` and
takes one `loss.backward()` (`train.py`, training loop). Goal: describe the loss **as data**: a list of
terms, each with a formula, a weight and which weights it updates. The `lossmix`, `route` and `bce` runs
should then differ only in a loss config, and old runs/recipes should behave exactly as before.

Another agent is editing `train.py` right now (the `--yt-aug` / `unroll(damage=...)` work). Implement
only after it finishes. Keep the `train.py` edits to the few spots listed below.

## 1. Loss config format
A `loss` object, written either inline in the experiment JSON (`"loss": {...}`) or as a preset file
`experiments/losses/<name>.json` selected with `--loss <name|path>`:

```json
{
  "terms": [
    {"name": "bce",  "fn": "bce",       "weight": 1.0},
    {"name": "topo", "fn": "cldice",    "weight": 0.2, "updates": ["topology"]},
    {"name": "iou",  "fn": "soft_iou",  "weight": 1.0, "updates": ["pixel"]},
    {"name": "biou", "fn": "soft_biou", "weight": 1.0, "updates": ["pixel"]}
  ],
  "groups": {
    "topology": ["core", "head.norm", "head.proj", "head.ctx"],
    "pixel":    ["image", "head.stack", "head.dy_out"]
  },
  "leak": 0.0
}
```

Rules:
- `updates` omitted means the term updates every weight.
- A group is a list of parameter-name prefixes, matched on `.` boundaries.
- A parameter in no group is **shared** and receives every term (`tok`, `init`, `head.z_out`).
- `leak` (0–1): each weight also gets `leak` × the terms routed away from it. `leak = 1` means no routing.
- Optional per-term `params` passed to the formula (e.g. `{"pos_weight": 1, "edge_weight": 4}` for bce,
  `{"iters": 10}` for cldice).
- The per-step weights `w_t` (`parse_step_weights`) multiply every term, as now.
- Startup checks, which raise an error: unknown `fn`; unknown group in `updates`; a prefix that matches
  no parameter (e.g. `image` with the image CNN off); a parameter in two groups.
- At startup, print each group's parameter count and the terms it receives.

## 2. Loss formulas: `losses.py` (keep `seg_loss` unchanged)
Add a registry `TERMS = {"bce", "dice", "cldice", "soft_iou", "soft_biou"}`. Each formula has the signature
`f(logits, target, valid, **params) -> scalar` and is computed in fp32 over valid pixels:
- `bce`: the BCE part of `seg_loss` (`pos_weight`, `edge_weight` with `edge_band`), moved into its own
  function. `seg_loss` then calls it, with the same maths.
- `dice`: the soft Dice part of `seg_loss`, moved out the same way.
- `cldice`: the existing `soft_cldice_loss`.
- `soft_iou` (new): `1 - (Σpt + 1) / (Σp + Σt - Σpt + 1)`.
- `soft_biou` (new), matching `metrics.py:46-49` (boundary = mask minus three 3×3 erosions):
  `bp = p - erode³(p)` using the existing `_soft_erode`, `bg = t - erode³(t)`, then `soft_iou(bp, bg)`
  over valid pixels. It's differentiable through `p`, and on binary masks it matches the metric apart
  from the frame/ignore margin.

## 3. Spec and routed backward: new `loss_spec.py`
- `LossSpec.from_config(cfg_dict)` and `LossSpec.from_legacy(pos_weight, dice_weight, edge_weight,
  cldice_weight)`. The legacy version gives bce, dice (if > 0) and cldice (if > 0), all on every weight,
  so old recipes produce the same loss.
- `spec.bind(model)`: resolves the groups to parameters, runs the startup checks, and buckets parameters
  by their coefficient vector over the terms (1, or `leak`, per term).
- `spec.terms(outputs, target, valid, step_weights) -> {name: L_j}`: one value per term, summed over
  steps.
- `spec.total(logits, target, valid)`: the unrouted sum for one output. Used for validation loss and
  diagnostics, replacing `seg_loss(*loss_args)`.
- `spec.backward(term_losses)`:
  - With **one bucket** (no routing): `sum(L_j).backward()`, the same as today with no overhead.
  - Otherwise, for each bucket `b`: `torch.autograd.grad(Σ_j c_bj L_j, params_b,
    retain_graph=not last, allow_unused=True)`, written into `p.grad`. That's 3 passes for `route`.
- `spec.conflict(term_losses)` (optional, every `--conflict-every` iterations, default 100): one gradient
  per term (with `retain_graph`, before the backward above), then the cosine between term pairs within
  each group (topology / pixel / shared). This measures the conflict in `lossmix` and `route` alike.

## 4. Wiring
- **`train.py`**, kept to these spots:
  - parser: add `--loss` (preset name, path or inline dict from the JSON) and `--conflict-every`
  - replace `loss_args = (...)` with `spec = resolve_loss(args)`. That's legacy unless `args.loss` is set,
    in which case print that the legacy loss flags are ignored. Then call `spec.bind(model)`.
  - training loop: replace the `step_losses` / `loss.backward()` lines with `spec.terms` + `spec.backward`.
    Keep `train_y{i}` as the unrouted total for each step.
  - `history_columns`: add `train_term_<name>` columns and `conflict_<group>_<a>_<b>` columns.
  - `record["loss_spec"]`: the resolved spec, so `check_run_dir` refuses to resume a run with a different
    loss.
- **`evaluation.py`**: change `validate(..., loss_args)` and `loop_diagnostics(..., loss_args)` to take
  `loss_fn` (= `spec.total`). Its other callers pass no loss, so they're unaffected. The 4-tuple stays
  accepted, wrapped into `seg_loss`, so `seams.py` / `examples.py` keep working.
- **Presets** in `experiments/losses/`:
  - `legacy_attempt11.json`: explicit equivalent of edge 4 + Dice + clDice 0.2, used to check
    equivalence
  - `bce.json`
  - `lossmix.json`: the same terms as `route`, with no `updates`
  - `route.json`
- **Docs**: in `docs/experiments/attempt11_design.md`, update the Implementation paragraph to the config
  format, change the soft BIoU wording to the metric-matching definition, and change the run commands to
  `--loss lossmix|route|bce`.

## Files
- `project_a/cli/losses.py`: split `bce`/`dice` out of `seg_loss`, add `soft_iou` and `soft_biou`, add
  the `TERMS` registry
- `project_a/cli/loss_spec.py` (new): config parsing, checks, parameter bucketing, routed backward,
  conflict logging
- `project_a/cli/train.py`: parser, spec construction, loss/backward block, history columns, run record
- `project_a/cli/evaluation.py`: `loss_fn` argument
- `project_a/cli/experiments/losses/*.json` (new): 4 presets
- `project_a/cli/tests/test_losses.py` (new)
- `docs/experiments/attempt11_design.md`

## Verification
Run with `project_a/cli/.venv/bin/python -m pytest tests/`. New tests in `tests/test_losses.py`:
1. `LossSpec.from_legacy(...)` total equals `seg_loss(...)` (value and gradient), for several flag
   combinations. `legacy_attempt11.json` equals the attempt11 flags.
2. `soft_iou` and `soft_biou` on binary masks match `metrics.py` IoU and Boundary IoU (masks away from
   the frame). Perfect prediction gives about 0; disjoint gives about 1.
3. Routing on a toy model with modules `a`, `b` and shared `c`:
   - each routed parameter's `.grad` equals the autograd gradient of only its assigned terms
   - `leak = 1` gives the same gradients as no routing
   - with no `updates` only one backward runs
4. The config checks raise for: unknown `fn`, unknown group, a prefix that matches nothing, overlapping
   groups.

Plus:

5. Existing tests still pass (`test_unroll`, `test_heads`, `test_metrics`, ...).
6. Smoke runs: `python train.py --demo --arch attempt11 --epochs 1 --loss route` and `--loss lossmix`. Check
   that the group sizes are printed, the history has term and conflict columns, and no errors occur. Then
   run legacy (no `--loss`) and check its loss matches the pre-change run on the same seed.
