#!/usr/bin/env python3
"""Train the refiner (submission/) on one cross-validation fold.

    python train_h0.py --val-fold 0                                   # H0 heads first (once per fold)
    python train.py --config experiments/attempt7.json --val-fold 0   # then the refiner

What one training step does, and why:
  1. Load full tiles of the training folds; random flip / 90-degree rotation per tile;
     optional stress augmentation (public make_stress.py recipe).
  2. Run the frozen encoder + H0 on the FULL tile, exactly like inference.
     With --h0-scheme oof, each tile's y0 comes from the H0 that never saw its fold.
  3. Take a random crop of features, y0 and labels, aligned to the patch grid, and tell
     the model where the crop sits in the tile (model.pos_offset).
  4. initialize() once, step() K times; loss = weighted sum over every step.
  5. AdamW + linear warmup + cosine decay, bf16 autocast, gradient clipping.

Choosing what to train:
  --config FILE      JSON of defaults for any flag below (dest names, e.g. "cldice_weight"),
                     plus optional "fold_overrides": {"3": {"lr": 1e-4}} applied when
                     --val-fold is 3. Flags on the command line override the file.
  --arch NAME        architecture preset from submission/config.py (default: ACTIVE)
  --set KEY=VALUE    architecture override, repeatable, e.g. --set core.layers=6

Validation on the held-out fold at K = 0, 1, 2, 4 (+ stress K = 4 with
--val-stress-manifest) keeps the best leaderboard-style score.

Writes to weights/<run>/fold<val>/ (or next to --output):
    refiner.safetensors        latest epoch; metadata holds the architecture config
    refiner_best.safetensors   best validation score
    refiner.resume.pt          for --resume
    run.json                   all settings, git commit, H0 used for validation/inference
    history.csv                one row per epoch (0 = before training): lr, train loss per step, gradient
                               norm per module and clip rate; on validation epochs val loss + quality /
                               IoU / clDice / BIoU per K, and the loop diagnostics (diag_*, evaluation.py)
    refiner_ema.safetensors    with --ema-decay: the EMA weights (tracking only, history columns val_ema_*)
"""
import argparse
import copy
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from safetensors.torch import save_file

from frozen_encoder import load_frozen_encoder
from data import (ALL_KINDS, DemoDataset, StressAugment, TileDataset, augment_tiles, degrade_logits,
                  degrade_logits_offgrid, random_crops, subset_rows)
from evaluation import (DIAG_STEPS, VAL_KS, loop_diagnostics, print_diagnostics, print_val,
                        selection_score, validate)
from losses import no_harm_loss, seg_loss, seg_terms
from splits import DEFAULT_FOLDS, default_data_root, fold_plan, read_folds
from submission.config import ACTIVE, apply_overrides, config_from_json, config_to_json, get_config
from submission.image import ImagePackedBase
from submission.model import build_refiner, detach_state

CORE_LIMIT, TOTAL_LIMIT = 5_000_000, 10_000_000      # proposed caps from the handout


def unroll(model, features, initial_logits, steps, detach_y=False, damage=None, warm=0, inputs=None):
    """Same loop as inference: initialize once, then call step() K times.

    detach_y=True (RAFT-style): the fed-back answer y_t is treated as a constant input,
    so each step is trained to improve whatever answer it is handed. Gradients still flow
    between steps through the memory z.
    damage (training only, --yt-aug): a function y -> damaged y. If given, it is applied to the input of
    ONE random later step (y_t fed into step t+1, t = 1..K-1), so later steps also get errors to repair.
    The returned outputs (and their losses) are the model's own, undamaged answers.
    warm (training only, --nograd-steps, track K3): run this many steps first under no_grad (TRM-style
    warm-up), detach z and y, then the `steps` returned outputs are loop positions warm+1 .. warm+steps.
    The model is the same; it is just trained on mid-loop states it produced itself.
    inputs: optional list; filled with the (detached) y_t handed to each returned step (--no-harm-weight).
    """
    state = model.initialize(features, initial_logits)
    current = initial_logits
    if warm > 0:
        with torch.no_grad():
            for _ in range(warm):
                state, current = model.step(features, state, current)
        state, current = detach_state(state), current.detach()
    damaged_at = random.randint(1, steps - 1) if damage is not None and steps > 1 else None
    outputs = []
    for t in range(steps):
        fed = current.detach() if detach_y else current
        if t == damaged_at:
            fed = damage(fed)
        if inputs is not None:
            inputs.append(fed.detach())
        state, current = model.step(features, state, fed)
        outputs.append(current)
    return outputs


def warmup_steps(args):
    """K3: number of no-grad warm-up steps for this batch (0 = start from y0 as at inference).
    Draws no random numbers when --nograd-steps is 0, so runs without it are unchanged."""
    if args.nograd_steps <= 0 or random.random() >= args.nograd_prob:
        return 0
    return random.randint(1, args.nograd_steps)


def offgrid_options(args):
    """--offgrid-kinds / --damage-strength as keyword arguments for data.degrade_logits_offgrid."""
    return {"kinds": getattr(args, "offgrid_kinds", None), "strength": getattr(args, "damage_strength", None) or (1.0, 1.0)}


def yt_damage(args, patch, target):
    """The --yt-aug damage for this batch (same kind as --y0-aug-kind), or None when off."""
    if args.yt_aug <= 0:
        return None
    if args.y0_aug_kind == "offgrid":
        return lambda y: degrade_logits_offgrid(y, args.yt_aug, patch, target, **offgrid_options(args))
    return lambda y: degrade_logits(y, args.yt_aug, patch)


def kind_list(text):
    """argparse type for --offgrid-kinds: comma list of data.ALL_KINDS names."""
    kinds = tuple(k.strip() for k in str(text).split(",") if k.strip())
    bad = [k for k in kinds if k not in ALL_KINDS]
    if not kinds or bad:
        raise argparse.ArgumentTypeError(f"expected a comma list of {', '.join(ALL_KINDS)}; got {text!r}")
    return kinds


def strength_range(text):
    """argparse type for --damage-strength: 'lo,hi' with 0 <= lo <= hi (or one number for both)."""
    try:
        parts = [float(x) for x in str(text).split(",")]
    except ValueError:
        parts = []
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or not 0 <= parts[0] <= parts[1]:
        raise argparse.ArgumentTypeError(f"expected lo,hi with 0 <= lo <= hi; got {text!r}")
    return tuple(parts)


def parse_step_weights(text, steps):
    """Per-step loss weights, normalized to sum to 1. Default: 1 per step, 2 on step 4."""
    if text is None:
        weights = [1.0] * steps
        if steps >= 4:
            weights[3] = 2.0
    else:
        weights = [float(x) for x in str(text).split(",")]
    if len(weights) != steps or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError(f"--step-weights needs {steps} non-negative numbers, got {text!r}")
    total = sum(weights)
    return [w / total for w in weights]


class ImageAux(nn.Module):
    """--image-aux-weight (docs/experiments/image_aux_loss.md): training-only linear probe on the image CNN's
    output E, paid with the edge-weighted BCE against the road mask, so the CNN gets a direct signal from
    epoch 1 instead of waiting for the core and head to start reading E.

    Lives in train.py, not in the model: checkpoints, export and inference are unchanged. A forward hook on
    model.image keeps the first E computed with gradients on in each unroll (step 1, or the first step after a
    --nograd-steps warm-up); E is the same at every step with image.cond=none. Call attach() after make_ema(),
    so the EMA copy does not inherit the hook.
    """

    def __init__(self, hidden):
        super().__init__()
        self.head = nn.Conv2d(hidden, 1, 1)
        self.edges = None
        self.handle = None

    def attach(self, model):
        self.handle = model.image.register_forward_hook(self._grab)

    def _grab(self, module, inputs, output):
        if self.edges is None and torch.is_grad_enabled():
            self.edges = output

    def reset(self):
        self.edges = None

    def logits(self):
        """Aux logits from the captured E (then cleared), or None if no grad-enabled step ran."""
        edges, self.edges = self.edges, None
        return None if edges is None else self.head(edges)


def aux_weight(args, epoch):
    """--image-aux-weight, faded linearly to 0 at --image-aux-fade epochs (0 = constant). epoch is 0-based."""
    if args.image_aux_fade <= 0:
        return args.image_aux_weight
    return args.image_aux_weight * max(0.0, 1.0 - epoch / args.image_aux_fade)


def make_ema(model):
    """--ema-decay (T1, docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md): a frozen copy of the model whose weights
    follow an exponential moving average. Tracking only: it never feeds the loss, the gradients or the optimizer."""
    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, model, decay, updates):
    """ema <- d * ema + (1 - d) * model, with d = min(decay, (1 + n) / (10 + n)) so early updates aren't stuck at init."""
    d = min(decay, (1 + updates) / (10 + updates))
    for e, q in zip(ema.parameters(), model.parameters()):
        e.lerp_(q.detach(), 1 - d)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


def ema_cells(results, stress=None):
    """EMA validation -> history.csv cells (val_ema_*), same metrics as val_cells."""
    return {"val_ema_" + k[len("val_"):]: v for k, v in val_cells(results, stress).items() if not k.startswith("val_loss")}


def save_weights(model, path, metadata):
    """Safetensors weights (no pickle) + string metadata, e.g. the architecture config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(state, str(path), metadata=metadata)
    return path


# Module groups for the gradient-conflict diagnostic (docs/historical/attempt11_design.md, loss routing):
# parameter-name prefixes, matched on "." boundaries; any other parameter is "shared".
GRAD_GROUPS = {"topology": ("core", "head.norm", "head.proj", "head.ctx"),
               "pixel": ("image", "head.stack", "head.dy_out")}
COS_GROUPS = ("all", "topology", "pixel", "shared")


def grad_group(name):
    for group, prefixes in GRAD_GROUPS.items():
        if any(name == q or name.startswith(q + ".") for q in prefixes):
            return group
    return "shared"


def param_groups(model, lr, weight_decay, image_lr_mult=1.0):
    """AdamW groups: weight decay on matrices (not on biases, norms or 'queries').

    With image_lr_mult != 1, the image CNN (`model.image`, parameters named image.*) gets its own two groups at
    lr * image_lr_mult, appended after the two base groups so group 0 stays the logged base lr. The LambdaLR
    schedule scales every group's initial lr by the same factor, so the ratio holds over warmup and cosine decay.
    With image_lr_mult == 1 the groups are exactly the original two.
    """
    split = image_lr_mult != 1.0
    groups = {(img, dec): [] for img in (False, True) for dec in (True, False)}
    for n, q in model.named_parameters():
        dec = q.ndim >= 2 and "queries" not in n
        img = split and n.startswith("image.")
        groups[(img, dec)].append(q)
    out = []
    for img in (False, True):
        for dec in (True, False):
            if img and not groups[(img, dec)]:
                continue
            out.append({"params": groups[(img, dec)], "weight_decay": weight_decay if dec else 0.0,
                        "lr": lr * (image_lr_mult if img else 1.0)})
    return out


def grad_cosines(model, loss_a, loss_b):
    """Cosine between the gradients of two losses w.r.t. the model's weights, overall and per GRAD_GROUP.

    Uses torch.autograd.grad with retain_graph=True, so the normal backward of the total loss can follow.
    Returns {group: cosine or None}; None when a group has no gradient from one of the losses."""
    named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    params = [q for _, q in named]
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, retain_graph=True, allow_unused=True)
    sums = {g: [0.0, 0.0, 0.0] for g in COS_GROUPS}                 # dot, |a|^2, |b|^2
    for (name, _), a, b in zip(named, ga, gb):
        if a is None or b is None:
            continue
        a, b = a.detach().float(), b.detach().float()
        dot, na, nb = (a * b).sum().item(), (a * a).sum().item(), (b * b).sum().item()
        for g in ("all", grad_group(name)):
            sums[g][0] += dot
            sums[g][1] += na
            sums[g][2] += nb
    return {g: (d / (na * nb) ** 0.5 if na > 0 and nb > 0 else None) for g, (d, na, nb) in sums.items()}


def history_columns(steps, modules):
    """Fixed history.csv header, so rows written before and after a resume line up."""
    columns = ["epoch", "lr", "train_loss", "train_y0", "train_input"]
    columns += [f"train_y{i}" for i in range(1, steps + 1)] + ["train_noharm", "train_warm", "train_aux"]
    columns += [f"grad_{name}" for name in modules] + ["grad_total", "clip_rate"]
    columns += [f"cos_topo_pix_{g}" for g in COS_GROUPS]                 # --log-grad-cos (empty when off)
    for k in VAL_KS:
        columns += [f"val_{name}_k{k}" for name in ("loss", "quality", "iou", "cldice", "biou")]
    columns += ["val_stress_quality_k4"]
    for k in VAL_KS[1:]:                                                 # --ema-decay (empty when off)
        columns += [f"val_ema_{name}_k{k}" for name in ("quality", "iou", "cldice", "biou")]
    columns += ["val_ema_stress_quality_k4", "val_ema_score"]
    columns += [f"diag_loss_t{t}" for t in range(DIAG_STEPS + 1)]
    for name in ("dy", "dz", "gate", "dh", "commit"):                    # dh: carried tokens (attempt12), commit: attempt13
        columns += [f"diag_{name}_t{t}" for t in range(1, DIAG_STEPS + 1)]
    return columns + [f"diag_quality_{name}" for name in ("k4", f"k{DIAG_STEPS}", "k4_reset", "k4_nofeedback")]


def module_grad_norms(model):
    """L2 norm of the gradient of each top-level module (tok, core, head, ...), before clipping."""
    norms = {}
    for name, module in model.named_children():
        grads = [q.grad.detach().float().norm() for q in module.parameters() if q.grad is not None]
        if grads:
            norms[name] = torch.stack(grads).norm().item()
    return norms


def val_cells(results, stress=None):
    """Validation results -> history.csv cells (metrics in %, as in the log)."""
    cells = {}
    for k, s in results.items():
        cells.update({f"val_loss_k{k}": s.get("loss"), f"val_quality_k{k}": 100 * s["quality"],
                      f"val_iou_k{k}": 100 * s["road_iou"], f"val_cldice_k{k}": 100 * s["cldice"],
                      f"val_biou_k{k}": 100 * s["boundary_iou"]})
    if stress is not None:
        cells["val_stress_quality_k4"] = 100 * stress[4]["quality"]
    return cells


def write_history(path, columns, rows):
    """Rewrite history.csv from the list of row dicts (missing cells stay empty)."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip() or None
    except OSError:
        return None


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="JSON file of defaults (see above)")
    p.add_argument("--run", default="dev", help="Run name: outputs go to weights/<run>/fold<val>/")
    p.add_argument("--output", type=Path, help="Override the refiner checkpoint path")
    # architecture
    p.add_argument("--arch", default=ACTIVE, help="Preset name in submission/config.py")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Architecture override, e.g. core.layers=6 (repeatable)")
    # data / folds / frozen encoder + H0
    p.add_argument("--data-root", type=Path, default=default_data_root(), help="Default: $ROADSEG_DATA")
    p.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--h0-scheme", choices=["oof", "halves"], default="oof")
    p.add_argument("--encoder", default="dinov2_vits14",
                   help="Encoder of the H0 heads: picks the default --h0-dir, checked against its plan.json")
    p.add_argument("--h0-dir", type=Path,
                   help="train_h0.py output for this fold (default weights/h0/<encoder>_<scheme>/fold<val>)")
    p.add_argument("--demo", action="store_true", help="Random data + staff demo baseline; checks the code only")
    p.add_argument("--fraction", type=float, default=1.0, help="Random fraction of training images")
    p.add_argument("--max-images", type=int, help="At most this many training images")
    p.add_argument("--val-max-images", type=int, help="Validate on at most this many fold images")
    p.add_argument("--val-every", type=int, default=1,
                   help="Validate every N epochs (always after the last). 0 = only before and after training")
    p.add_argument("--diag-images", type=int, default=50,
                   help="Validation tiles for the loop diagnostics at every validation (0 = off)")
    p.add_argument("--val-stress-manifest", type=Path,
                   help="Stress copy of the val fold (splits.py manifest --stress); enables the full score")
    # training recipe
    p.add_argument("--y0-aug", type=float, default=0.0,
                   help="Probability per tile of degrading y0 (refiner input only), e.g. 0.5")
    p.add_argument("--yt-aug", type=float, default=0.0,
                   help="Probability per tile of also damaging the answer y_t fed into one random later step "
                        "(t = 1..K-1), with the same kind as --y0-aug-kind, e.g. 0.5 (0 = off)")
    p.add_argument("--y0-aug-kind", choices=["grid", "offgrid"], default="grid",
                   help="grid: damage whole patch cells (attempt8-10); offgrid: blobs, gaps along true roads, "
                        "false road strokes and blur at random offsets (data.degrade_logits_offgrid)")
    p.add_argument("--offgrid-kinds", type=kind_list, default=None,
                   help="offgrid only: comma list of damage kinds to draw from (default: the six of attempt11, "
                        "data.OFFGRID_KINDS). Add dilate,erode for edge-shifting damage (track K2)")
    p.add_argument("--damage-strength", type=strength_range, default=None,
                   help="offgrid only: lo,hi; each damaged tile is blended y + s*(damaged - y), s ~ U(lo, hi) "
                        "(default 1,1 = full damage as before), e.g. 0.25,1 for inputs of many qualities (K2)")
    p.add_argument("--detach-y", action="store_true",
                   help="Do not backpropagate through the fed-back answer y_t (RAFT-style)")
    p.add_argument("--nograd-steps", type=int, default=0, metavar="J",
                   help="K3 (TRM-style): with probability --nograd-prob, run j ~ U{1..J} steps under no_grad first, "
                        "detach, then the usual --steps steps with gradient and loss (0 = off)")
    p.add_argument("--nograd-prob", type=float, default=0.5,
                   help="Share of batches that get the no-grad warm-up (the rest start from y0, as at inference)")
    p.add_argument("--no-harm-weight", type=float, default=0.0,
                   help="Extra loss on pixels a step makes WORSE: mean relu(BCE(y_t+1) - BCE(y_t)) over valid "
                        "pixels, y_t = the answer the step was handed (a constant); summed with the step weights")
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="T1: also keep an EMA of the weights (e.g. 0.999), validated and saved as refiner_ema.safetensors "
                        "next to the raw model. Tracking only: training and best-checkpoint selection are unchanged (0 = off)")
    p.add_argument("--resume", type=Path, help="refiner.resume.pt written by a previous run")
    p.add_argument("--steps", type=int, default=4, choices=range(1, 9), metavar="K",
                   help="Unrolled steps during training (loss on every step)")
    p.add_argument("--step-weights", help="Comma list, one per step, e.g. 1,1,1,2 (default)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=int, default=512, help="Training crop size in pixels")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--image-lr-mult", type=float, default=1.0,
                   help="Learning-rate multiplier for the image CNN (model.image) only; it starts gradient-starved")
    p.add_argument("--image-aux-weight", type=float, default=0.0,
                   help="Auxiliary loss on the image CNN's output E: a 1x1 conv on E predicts the road mask, paid "
                        "with the (edge-weighted) BCE; training only, not part of the model (0 = off), e.g. 0.2")
    p.add_argument("--image-aux-fade", type=int, default=0, metavar="EPOCHS",
                   help="Fade --image-aux-weight linearly to 0 at this epoch (0 = keep it constant)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=500, help="Linear warmup iterations")
    p.add_argument("--pos-weight", type=float, default=1.0,
                   help="BCE weight on road pixels. Keep 1 with Dice; >1 over-predicts road at threshold 0.5")
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--cldice-weight", type=float, default=0.0, help="Soft-clDice loss weight (0 = off)")
    p.add_argument("--skel-recall-weight", type=float, default=0.0,
                   help="Skeleton recall loss weight: 1 - share of the true centreline covered (hole-proof; 0 = off)")
    p.add_argument("--log-grad-cos", type=int, default=0, metavar="N",
                   help="Every N iterations, log the cosine between the clDice and the soft IoU/BIoU gradients, "
                        "overall and per module group (needs --cldice-weight and --iou/--biou-weight; 0 = off)")
    p.add_argument("--iou-weight", type=float, default=0.0, help="Soft road IoU loss weight (0 = off)")
    p.add_argument("--biou-weight", type=float, default=0.0,
                   help="Soft Boundary IoU loss weight, same band as the metric (0 = off), e.g. 0.5")
    p.add_argument("--edge-weight", type=float, default=1.0,
                   help="BCE multiplier on pixels within 3 px of a road edge (1 = off), e.g. 4")
    p.add_argument("--stress-aug", type=float, default=0.3,
                   help="Probability of a shadow/occlusion/blur corruption per training tile (0 = off)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p


def parse_args(argv=None):
    """Command line > fold_overrides[val fold] > config file > built-in defaults."""
    p = build_parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    pre.add_argument("--val-fold", type=int)
    known, _ = pre.parse_known_args(argv)
    if known.config:
        file_cfg = json.loads(known.config.read_text())
        fold_overrides = file_cfg.pop("fold_overrides", {})
        val_fold = known.val_fold if known.val_fold is not None else file_cfg.get("val_fold", 0)
        file_cfg.update(fold_overrides.get(str(val_fold), {}))
        dests = {a.dest for a in p._actions}
        unknown = sorted(set(file_cfg) - dests - {"comment"})
        if unknown:
            p.error(f"{known.config}: unknown keys {unknown}")
        file_cfg.pop("comment", None)
        for key in ("data_root", "folds", "h0_dir", "output", "resume", "val_stress_manifest"):
            if file_cfg.get(key) is not None:
                file_cfg[key] = Path(file_cfg[key])
        p.set_defaults(**file_cfg)
    return p, p.parse_args(argv)


def check_h0_dir(args, p):
    """The train_h0.py output folder for this fold, after checking it matches scheme and fold."""
    if args.data_root is None:
        p.error("--data-root or $ROADSEG_DATA is required unless --demo")
    h0_dir = args.h0_dir or Path("weights/h0") / f"{args.encoder}_{args.h0_scheme}" / f"fold{args.val_fold}"
    plan_file = h0_dir / "plan.json"
    if not plan_file.exists():
        p.error(f"{plan_file} not found: run train_h0.py --val-fold {args.val_fold} "
                f"--h0-scheme {args.h0_scheme} --encoder {args.encoder} first")
    saved = json.loads(plan_file.read_text())
    if saved["scheme"] != args.h0_scheme or saved["val_fold"] != args.val_fold:
        p.error(f"{h0_dir} was trained for scheme {saved['scheme']} / fold {saved['val_fold']}, "
                f"not {args.h0_scheme} / fold {args.val_fold}")
    if args.h0_dir is None and saved.get("encoder") != args.encoder:
        p.error(f"{h0_dir} holds {saved.get('encoder')} heads, not {args.encoder}")
    return h0_dir


# Settings that may differ when the same run is resumed (machine, job, code version).
VOLATILE_KEYS = {"resume", "workers", "device", "git_commit", "config"}


def check_run_dir(run_file, record, args, p, resume_path):
    """Refuse to write into a run folder that belongs to a different run, or to restart one silently.

    Run folders are shared (runs/ on the SCC), and jobs/train.sh resumes automatically
    when a resume file exists, so two people using the same --run would otherwise
    continue each other's training.
    """
    if not run_file.exists():
        return
    old = json.loads(run_file.read_text())
    new = json.loads(json.dumps(record))                   # same types as the saved file
    if isinstance(old.get("refiner_cfg"), dict):
        # Config fields added later (e.g. head.dy_cap) are missing from older run.json files: fill them with
        # their defaults so a run started by older code can still be resumed by newer code.
        old["refiner_cfg"] = json.loads(json.dumps(asdict(config_from_json(json.dumps(old["refiner_cfg"])))))
    for key in set(new) - set(old):                        # flags added later (e.g. --nograd-steps): their default
        default = p.get_default(key)
        if default is not None:
            old[key] = json.loads(json.dumps(str(default) if isinstance(default, Path) else default))
    diff = sorted(k for k in set(old) | set(new) if k not in VOLATILE_KEYS and old.get(k) != new.get(k))
    if diff:
        p.error(f"{run_file.parent} already holds a run with different settings ({', '.join(diff)}); "
                f"choose a new --run")
    if not args.resume:
        p.error(f"{run_file.parent} already holds this run: pass --resume {resume_path} to continue it, "
                f"or choose a new --run")


def main(argv=None):
    p, args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    weights = parse_step_weights(args.step_weights, args.steps)
    cfg = apply_overrides(get_config(args.arch), args.set)
    out = args.output or Path("weights") / args.run / f"fold{args.val_fold}" / "refiner.safetensors"
    out = out.with_suffix(".safetensors")

    # Data and the frozen encoder + H0 head(s).
    eval_h0_path, route = None, None
    if args.demo:
        from baseline import DemoBaseline
        train_base = eval_base = DemoBaseline().to(device).eval()
        dataset, val_rows, workers = DemoDataset(), [], 0
    else:
        h0_dir = check_h0_dir(args, p)
        plan = fold_plan(read_folds(args.folds, args.data_root), args.val_fold, args.h0_scheme)
        train_names = sorted(set(plan["route"].values()))
        train_base = load_frozen_encoder([h0_dir / f"h0_{n}.safetensors" for n in train_names], device)
        eval_h0_path = h0_dir / f"h0_{plan['eval_h0']}.safetensors"
        eval_base = load_frozen_encoder(eval_h0_path, device, encoder=train_base.encoder)
        route = {image_id: train_names.index(name) for image_id, name in plan["route"].items()}
        rows = subset_rows(plan["refiner"], args.fraction, args.max_images, args.seed)
        transform = StressAugment(args.stress_aug) if args.stress_aug > 0 else None
        dataset, workers = TileDataset(rows, transform), args.workers
        val_rows = subset_rows(plan["val"], 1.0, args.val_max_images, args.seed)
        print(f"fold {args.val_fold} ({args.h0_scheme}): y0 for training from "
              f"{', '.join('h0_' + n for n in train_names)}; validation/inference H0 {eval_h0_path.name}")
    if cfg.image.use:       # the refiner sees the image inside the loop: pack it into f
        train_base = ImagePackedBase(train_base, cfg.image.stride)
        eval_base = ImagePackedBase(eval_base, cfg.image.stride)
    for b in (train_base, eval_base):
        b.requires_grad_(False)
    print(f"{len(dataset)} training images, {len(val_rows)} validation images")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == "cuda", drop_last=len(dataset) > args.batch_size,
                        persistent_workers=workers > 0)

    # Model.
    model = build_refiner(train_base.feature_channels, cfg).to(device)
    n_total = sum(q.numel() for q in model.parameters())
    n_core = sum(q.numel() for q in model.core.parameters())
    print(f"arch {args.arch}" + (f" + {args.set}" if args.set else "")
          + f": refiner params {n_total:,} (core {n_core:,}); proposed caps: core 5M, total 10M")
    if n_core > CORE_LIMIT or n_total > TOTAL_LIMIT:
        print("WARNING: over the proposed parameter caps")
    meta = {"refiner_cfg": config_to_json(cfg), "arch": args.arch, "overrides": json.dumps(args.set),
            "h0_scheme": args.h0_scheme, "val_fold": str(args.val_fold),
            "eval_h0": str(eval_h0_path) if eval_h0_path else "demo"}

    opt = torch.optim.AdamW(param_groups(model, args.lr, args.weight_decay, args.image_lr_mult), lr=args.lr)
    if args.image_lr_mult != 1.0:
        n_img = sum(q.numel() for g in opt.param_groups[2:] for q in g["params"])
        print(f"image CNN lr x{args.image_lr_mult:g} ({n_img:,} params)")
    aux = None
    if args.image_aux_weight > 0:
        if not cfg.image.use:
            p.error("--image-aux-weight needs the image CNN (image.use)")
        aux = ImageAux(cfg.image.hidden).to(device)
        opt.add_param_group({"params": [aux.head.weight], "weight_decay": args.weight_decay, "lr": args.lr})
        opt.add_param_group({"params": [aux.head.bias], "weight_decay": 0.0, "lr": args.lr})
        print(f"image aux loss: weight {args.image_aux_weight:g}"
              + (f", fading to 0 at epoch {args.image_aux_fade}" if args.image_aux_fade > 0 else "")
              + f" (training-only head, {sum(q.numel() for q in aux.parameters())} params)")
    total_iters = max(1, args.epochs * len(loader))
    warmup = min(args.warmup, max(1, total_iters // 10))

    def lr_factor(it):
        if it < warmup:
            return (it + 1) / warmup
        progress = min(1.0, (it - warmup) / max(1, total_iters - warmup))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    ema, ema_updates = (make_ema(model), 0) if args.ema_decay > 0 else (None, 0)
    if aux is not None:
        aux.attach(model)                            # after make_ema: the EMA copy gets no hook

    # Paths, run record, resume.
    best_path = out.with_name(out.stem + "_best.safetensors")
    resume_path = out.with_name(out.stem + ".resume.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    record.update({"refiner_cfg": asdict(cfg), "git_commit": git_commit(), "eval_h0": meta["eval_h0"],
                   "params": n_total, "core_params": n_core})
    check_run_dir(out.with_name("run.json"), record, args, p, resume_path)
    out.with_name("run.json").write_text(json.dumps(record, indent=1))
    start_epoch, best_score, best_epoch = 0, -1.0, None
    modules = [name for name, m in model.named_children() if any(True for _ in m.parameters())]
    history_path, columns, history = out.with_name("history.csv"), history_columns(args.steps, modules), []
    diag_rows = val_rows[:args.diag_images] if val_rows else []
    if args.resume:
        ckpt = torch.load(str(args.resume), map_location=device, weights_only=False)  # our own file
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_epoch, best_score, best_epoch = ckpt["epoch"], ckpt["best_score"], ckpt["best_epoch"]
        if aux is not None:
            aux.head.load_state_dict(ckpt["aux"])
        if ema is not None:
            if "ema" in ckpt:
                ema.load_state_dict(ckpt["ema"])
                ema_updates = ckpt.get("ema_updates", 0)
            else:                                    # run started without --ema-decay: start the EMA here
                ema.load_state_dict(model.state_dict())
        print(f"Resumed from {args.resume} at epoch {start_epoch}")
        if history_path.is_file():          # keep rows up to the resumed epoch (drop a half-finished one)
            with open(history_path, newline="") as fh:
                history = [r for r in csv.DictReader(fh) if int(r["epoch"]) <= start_epoch]

    stress_rows = None
    if args.val_stress_manifest:
        from common import load_manifest
        stress_rows = load_manifest(args.val_stress_manifest)
    loss_args = (args.pos_weight, args.dice_weight, args.edge_weight, args.cldice_weight,
                 args.iou_weight, args.biou_weight, args.skel_recall_weight)
    if val_rows and start_epoch == 0:
        start = validate(model, eval_base, val_rows, device, loss_args=loss_args)
        start_stress = validate(model, eval_base, stress_rows, device, ks=(0, 4)) if stress_rows else None
        print_val(start, "before training", start_stress)
        row = {"epoch": 0, **val_cells(start, start_stress)}
        if diag_rows:
            diag = loop_diagnostics(model, eval_base, diag_rows, device, loss_args)
            print_diagnostics(diag, len(diag_rows))
            row.update({f"diag_{key}": value for key, value in diag.items()})
        history.append(row)
        write_history(history_path, columns, history)
        print(f"  frozen encoder + H0 alone (K=0): quality {100 * start[0]['quality']:.2f}  <- the number to beat")

    # Train.
    iteration = 0                                    # training iterations so far (for --log-grad-cos)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        total = base_total = in_total = harm_total = warm_total = aux_total = 0.0
        w_aux = aux_weight(args, epoch) if aux is not None else 0.0
        step_totals = [0.0] * args.steps                   # loss of y1 .. yK
        grad_totals, grad_norm_total, clipped = {name: 0.0 for name in modules}, 0.0, 0
        cos_sums, cos_counts = {g: 0.0 for g in COS_GROUPS}, {g: 0 for g in COS_GROUPS}
        for image, target, valid, ids in loader:
            image, target, valid = (t.to(device, non_blocking=True) for t in (image, target, valid))
            image, target, valid = augment_tiles(image, target, valid)
            with torch.no_grad():                                             # full tile, fp32
                if route is None:
                    features, initial_logits = train_base(image)
                else:
                    features, initial_logits = train_base(image, [route[i] for i in ids])
            features, initial_logits, target, valid, offsets = random_crops(
                features, initial_logits, target, valid, args.crop, model.patch)
            model.pos_offset = offsets                                        # true crop position
            if args.y0_aug_kind == "offgrid":
                refiner_in = degrade_logits_offgrid(initial_logits, args.y0_aug, model.patch, target,
                                                    **offgrid_options(args))
            else:
                refiner_in = degrade_logits(initial_logits, args.y0_aug, model.patch)
            warm = warmup_steps(args)
            fed = [] if args.no_harm_weight > 0 else None
            if aux is not None:
                aux.reset()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                outputs = unroll(model, features, refiner_in, args.steps, args.detach_y,
                                 damage=yt_damage(args, model.patch, target), warm=warm, inputs=fed)
                aux_logits = aux.logits() if aux is not None and w_aux > 0 else None
            step_losses = [seg_loss(y, target, valid, *loss_args) for y in outputs]
            loss = sum(w * l for w, l in zip(weights, step_losses))
            warm_total += warm
            if aux_logits is not None:
                # BCE only (edge-weighted like the main loss), no Dice / clDice: a probe, not a second model
                aux_loss = seg_loss(aux_logits, target, valid, args.pos_weight, 0.0, args.edge_weight)
                loss = loss + w_aux * aux_loss
                aux_total += aux_loss.item()
            if fed is not None:
                harm = sum(w * no_harm_loss(y, x, target, valid, args.pos_weight)
                           for w, y, x in zip(weights, outputs, fed))
                loss = loss + args.no_harm_weight * harm
                harm_total += harm.item()
            opt.zero_grad(set_to_none=True)
            iteration += 1
            if args.log_grad_cos > 0 and iteration % args.log_grad_cos == 0:
                # before loss.backward(), which then frees the graph as usual
                terms = [seg_terms(y, target, valid, *loss_args) for y in outputs]
                if all(t["topo"] is not None and t["pix"] is not None for t in terms):
                    topo = sum(w * t["topo"] for w, t in zip(weights, terms))
                    pix = sum(w * t["pix"] for w, t in zip(weights, terms))
                    for g, c in grad_cosines(model, topo, pix).items():
                        if c is not None:
                            cos_sums[g] += c
                            cos_counts[g] += 1
            loss.backward()
            for name, norm in module_grad_norms(model).items():                 # before clipping
                grad_totals[name] += norm
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            grad_norm_total += norm
            clipped += norm > 1.0
            opt.step()
            sched.step()
            if ema is not None:
                update_ema(ema, model, args.ema_decay, ema_updates)
                ema_updates += 1
            model.pos_offset = None
            total += loss.item()
            with torch.no_grad():
                base_total += seg_loss(initial_logits, target, valid, *loss_args).item()
                in_total += seg_loss(refiner_in, target, valid, *loss_args).item()
            for i, l in enumerate(step_losses):
                step_totals[i] += l.item()
        n = max(len(loader), 1)
        peak = (f", peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                if device.type == "cuda" else "")
        print(f"epoch {epoch + 1}/{args.epochs}: loss {total / n:.4f}, "
              f"lr {sched.get_last_lr()[0]:.2e}{peak}", flush=True)
        print("  train loss by step:  y0 " + f"{base_total / n:.4f} (input {in_total / n:.4f})"
              + "".join(f" | y{i + 1} {s / n:.4f}" for i, s in enumerate(step_totals))
              + (f" | no-harm {harm_total / n:.5f}" if args.no_harm_weight > 0 else "")
              + (f" | mean warm-up {warm_total / n:.2f} steps" if args.nograd_steps > 0 else "")
              + (f" | image aux {aux_total / n:.4f} (x{w_aux:.3g})" if aux is not None else ""), flush=True)
        print("  grad norm:  " + " | ".join(f"{name} {g / n:.3f}" for name, g in grad_totals.items())
              + f" | total {grad_norm_total / n:.3f}, clipped {100 * clipped / n:.0f}% of iterations", flush=True)
        cos_means = {g: cos_sums[g] / cos_counts[g] for g in COS_GROUPS if cos_counts[g]}
        if cos_means:
            print("  grad cos(clDice, IoU+BIoU):  " + " | ".join(f"{g} {c:+.3f}" for g, c in cos_means.items())
                  + f"  ({cos_counts['all']} samples)", flush=True)
        save_weights(model, out, meta)
        row = {"epoch": epoch + 1, "lr": sched.get_last_lr()[0], "train_loss": total / n,
               "train_y0": base_total / n, "train_input": in_total / n,
               **{f"train_y{i + 1}": s / n for i, s in enumerate(step_totals)},
               "train_noharm": harm_total / n if args.no_harm_weight > 0 else None,
               "train_warm": warm_total / n,
               "train_aux": aux_total / n if aux is not None else None,
               **{f"grad_{name}": g / n for name, g in grad_totals.items()},
               "grad_total": grad_norm_total / n, "clip_rate": clipped / n,
               **{f"cos_topo_pix_{g}": c for g, c in cos_means.items()}}

        last = epoch + 1 == args.epochs
        if val_rows and (last or (args.val_every > 0 and (epoch + 1) % args.val_every == 0)):
            results = validate(model, eval_base, val_rows, device, loss_args=loss_args)
            stress = validate(model, eval_base, stress_rows, device, ks=(4,)) if stress_rows else None
            print_val(results, f"epoch {epoch + 1}", stress)
            row.update(val_cells(results, stress))
            if diag_rows:
                diag = loop_diagnostics(model, eval_base, diag_rows, device, loss_args)
                print_diagnostics(diag, len(diag_rows))
                row.update({f"diag_{key}": value for key, value in diag.items()})
            score = selection_score(results, stress)
            if ema is not None:                      # tracking only: never used to pick refiner_best
                ema_res = validate(ema, eval_base, val_rows, device, ks=VAL_KS[1:])
                ema_stress = validate(ema, eval_base, stress_rows, device, ks=(4,)) if stress_rows else None
                print_val(ema_res, f"epoch {epoch + 1} EMA", ema_stress)
                ema_score = selection_score(ema_res, ema_stress)
                row.update({**ema_cells(ema_res, ema_stress), "val_ema_score": 100 * ema_score})
                print(f"  EMA score {100 * ema_score:.2f} vs raw {100 * score:.2f}", flush=True)
                save_weights(ema, out.with_name(out.stem + "_ema.safetensors"),
                             {**meta, "epoch": str(epoch + 1), "ema_decay": str(args.ema_decay)})
            if score > best_score:
                best_score, best_epoch = score, epoch + 1
                save_weights(model, best_path, {**meta, "epoch": str(best_epoch)})
                print(f"  new best (leaderboard-style score {100 * score:.2f}) -> {best_path}", flush=True)
        history.append(row)
        write_history(history_path, columns, history)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "best_score": best_score, "best_epoch": best_epoch,
                    **({"ema": ema.state_dict(), "ema_updates": ema_updates} if ema is not None else {}),
                    **({"aux": aux.head.state_dict()} if aux is not None else {})},
                   str(resume_path))

    print(f"Saved {out}" + (" (DEMO ONLY: random data)" if args.demo else ""))
    if val_rows:
        print(f"Best epoch {best_epoch}: score {100 * best_score:.2f} -> {best_path}")


if __name__ == "__main__":
    main()
