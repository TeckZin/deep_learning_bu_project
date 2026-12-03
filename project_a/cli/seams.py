"""Seams on the 16-px patch grid, and what fix A (blurring the head's coarse map) does to them, at inference.

docs/experiments/attempt10_patch_seams.md: SpatialHead turns every core token into its own 16x16 block of
logit changes (`coarse`, via pixel_shuffle) and adds it straight into dy, so neighbouring blocks can disagree
where they meet. Fix A smooths `coarse` with a fixed separable tent filter. This script patches the head at
inference only (the submission code is unchanged) and compares, on the same images and weights:

  none       the trained head as is
  add16      tent (half-width 16 px) on the coarse map that is added into dy; the CNN still sees raw coarse
  both16     tent on coarse for both the added term and the CNN input
  add8       as add16 with half-width 8 px

For each variant: pooled quality / IoU / clDice / Boundary IoU at K=1, 2, 4 (exactly as validation: counts
summed over images), and three seam measures on K=0 (H0), K=1 and K=4:
  jump ratio   mean |logit change| between neighbouring pixels across a block edge / inside a block,
               over pixel pairs touching true or predicted road
  holes on edge  share of small enclosed holes (predicted non-road, <= 64 px, not touching the tile border)
               lying on block-edge pixels (rows/cols 0 or 15 of a block: 23.4% if spread evenly)
  miss edge / centre  missed road (FN / road) on block-edge pixels vs block-centre pixels (rows and cols 6-9)

    python seams.py --weights weights/fdzeolla-attempt10/fold0/refiner_best.safetensors \
        --h0 weights/h0/dinov2_vits14_oof/fold0/h0_all.safetensors --val-fold 0 --out runs/eval/seams_f0
    python seams.py ... --max-images 5 --device cpu        # quick check
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from data import load_image
from evaluation import _labels
from examples import load_model
from metrics import Counts, image_counts, summarize
from splits import DEFAULT_FOLDS, default_data_root, read_folds

BLOCK = 16
KS = (1, 2, 4)
VARIANTS = {"none": (0, False), "add16": (16, False), "both16": (16, True), "add8": (8, False)}
HOLE_MAX = 64


# ---- fix A ----

def tent(x, half):
    """Separable tent (triangle) filter of half-width `half` px, normalized, edge-replicated."""
    w = torch.cat([torch.arange(1, half + 1), torch.arange(half - 1, 0, -1)]).to(x)
    w = w / w.sum()
    c = x.shape[1]
    x = F.pad(x, (half - 1, half - 1, half - 1, half - 1), mode="replicate")
    x = F.conv2d(x, w.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, w.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def patch_head(head, half, blur_input):
    """Replace head.forward by SpatialHead.forward with `coarse` blurred (copy of output_heads.SpatialHead)."""
    def forward(tokens, h, w, logits, z, edges=None):
        H, W = logits.shape[-2:]
        B = tokens.shape[0]
        t = head.norm(tokens)
        x = head.proj(t).transpose(1, 2).reshape(B, head.patch * head.patch, h, w)
        coarse = F.pixel_shuffle(x, head.patch)
        if tuple(coarse.shape[-2:]) != (H, W):
            coarse = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False)
        smooth = tent(coarse, half) if half else coarse
        inputs = [smooth if blur_input else coarse, logits.sigmoid().to(coarse.dtype)]
        if head.ctx is not None:
            c = head.ctx(t).transpose(1, 2).reshape(B, -1, h, w)
            inputs.append(F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False).to(coarse.dtype))
        if edges is not None:
            inputs.append(edges.to(coarse.dtype))
        inputs.append(F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False).to(coarse.dtype))
        feats = head.stack(torch.cat(inputs, dim=1))
        r, g = head.dy_out(feats).chunk(2, dim=1)
        dy = (smooth + r) * torch.sigmoid(g + 2.0)
        pooled = F.adaptive_avg_pool2d(feats, z.shape[-2:])
        u, c = head.z_out(torch.cat([pooled, z.to(pooled.dtype)], dim=1)).chunk(2, dim=1)
        u = torch.sigmoid(u)
        head.gate_mean = u.detach().float().mean()
        return dy, (1 - u) * z + u * torch.tanh(c)
    head.forward = forward


# ---- seam measures ----

def grid_masks(H, W):
    r, c = np.arange(H) % BLOCK, np.arange(W) % BLOCK
    edge_r, edge_c = np.isin(r, (0, BLOCK - 1)), np.isin(c, (0, BLOCK - 1))
    mid_r, mid_c = (r >= 6) & (r <= 9), (c >= 6) & (c <= 9)
    edge = edge_r[:, None] | edge_c[None, :]
    centre = mid_r[:, None] & mid_c[None, :]
    return edge, centre


def seam_sums(logit, labels):
    """Sums to pool over images (ratios are taken at the end)."""
    valid, road = labels != 0, labels == 3
    pred = logit > 0
    near = road | pred
    out = {}
    jumps = {"edge": [0.0, 0], "inside": [0.0, 0]}
    for axis in (0, 1):
        d = np.abs(np.diff(logit, axis=axis))
        a = [slice(None)] * 2
        a[axis] = slice(1, None)
        b = [slice(None)] * 2
        b[axis] = slice(None, -1)
        keep = (near[tuple(a)] | near[tuple(b)]) & valid[tuple(a)] & valid[tuple(b)]
        n = logit.shape[axis] - 1
        across = (np.arange(n) % BLOCK) == BLOCK - 1          # pair (i, i+1) straddles a block edge
        across = across[:, None] if axis == 0 else across[None, :]
        across = np.broadcast_to(across, d.shape)
        for name, m in (("edge", keep & across), ("inside", keep & ~across)):
            jumps[name][0] += float(d[m].sum())
            jumps[name][1] += int(m.sum())
    out["jump_edge"], out["n_edge"] = jumps["edge"]
    out["jump_inside"], out["n_inside"] = jumps["inside"]

    edge, centre = grid_masks(*logit.shape)
    comp, n = ndimage.label(~pred)
    sizes = np.bincount(comp.ravel())
    border = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
    small = (sizes <= HOLE_MAX)
    small[0] = False
    small[border] = False
    holes = small[comp]
    out["hole_px"], out["hole_px_edge"] = int(holes.sum()), int((holes & edge).sum())
    out["holes"] = int(small.sum())
    rr, cc = np.nonzero(holes)                               # where inside the 16x16 block the holes sit
    out["hole_pos"] = np.bincount((rr % BLOCK) * BLOCK + (cc % BLOCK), minlength=BLOCK * BLOCK)
    miss = road & ~pred & valid
    out["road_edge"], out["miss_edge"] = int((road & valid & edge).sum()), int((miss & edge).sum())
    out["road_centre"], out["miss_centre"] = int((road & valid & centre).sum()), int((miss & centre).sum())
    return out


def add(total, part):
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def seam_summary(s):
    div = lambda a, b: a / b if b else float("nan")
    pos = np.asarray(s.get("hole_pos", np.zeros(BLOCK * BLOCK)), dtype=float)
    share = pos / pos.sum() if pos.sum() else pos
    top = [(int(i) // BLOCK, int(i) % BLOCK, round(100 * float(share[i]), 1)) for i in np.argsort(-share)[:4]]
    return {"hole_top": top, "hole_map": [[round(100 * float(v), 2) for v in row] for row in share.reshape(BLOCK, BLOCK)],
            "jump_ratio": div(s["jump_edge"] / max(s["n_edge"], 1), s["jump_inside"] / max(s["n_inside"], 1)),
            "holes": s["holes"], "holes_on_edge": 100 * div(s["hole_px_edge"], s["hole_px"]),
            "miss_edge": 100 * div(s["miss_edge"], s["road_edge"]),
            "miss_centre": 100 * div(s["miss_centre"], s["road_centre"])}


# ---- main ----

@torch.no_grad()
def unroll(model, features, y0, steps=max(KS)):
    state, y, out = model.initialize(features, y0), y0, {}
    for t in range(1, steps + 1):
        state, y = model.step(features, state, y)
        if t in KS:
            out[t] = y
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--h0", type=Path, required=True)
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    p.add_argument("--data-root", type=Path, default=default_data_root())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-images", type=int)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.data_root is None:
        p.error("--data-root or $ROADSEG_DATA is required")
    variants = args.variants.split(",")
    device = torch.device(args.device)
    model, base = load_model(args.weights, args.h0, device)
    if type(model.head).__name__ != "SpatialHead":
        raise SystemExit(f"fix A is written for SpatialHead, this model has {type(model.head).__name__}")
    if getattr(model.head, "coarse", "shuffle") != "shuffle" and variants != ["none"]:
        # The blur variants patch the pixel_shuffle head; other heads are only measured as trained.
        print(f"head.coarse={model.head.coarse!r}: measuring the trained head only (variant 'none')")
        variants = ["none"]
    rows = [r for r in read_folds(args.folds, args.data_root) if r["fold"] == args.val_fold]
    present = [r for r in rows if Path(r["image"]).exists() and Path(r["label"]).exists()]
    if len(present) < len(rows):
        print(f"{len(rows) - len(present)} of {len(rows)} fold-{args.val_fold} images are not on disk; skipped")
    rows = present[:args.max_images] if args.max_images else present
    args.out.mkdir(parents=True, exist_ok=True)

    counts = {(v, k): Counts() for v in variants for k in KS}
    counts.update({("h0", 0): Counts()})
    seams = {}
    original = model.head.forward
    for i, r in enumerate(rows):
        image, labels = load_image(r["image"])[None].to(device), _labels(r)
        with torch.no_grad():
            features, y0 = base(image)
        y0np = y0.float()[0, 0].cpu().numpy()
        counts[("h0", 0)] += image_counts(1 / (1 + np.exp(-y0np)), labels)
        add(seams.setdefault(("h0", 0), {}), seam_sums(y0np, labels))
        for v in variants:
            half, blur_input = VARIANTS[v]
            model.head.forward = original
            if half:
                patch_head(model.head, half, blur_input)
            for k, y in unroll(model, features, y0).items():
                y = y.float()[0, 0].cpu().numpy()
                counts[(v, k)] += image_counts(1 / (1 + np.exp(-y)), labels)
                if k in (1, 4):
                    add(seams.setdefault((v, k), {}), seam_sums(y, labels))
        if (i + 1) % 50 == 0 or i + 1 == len(rows) or len(rows) <= 20:
            print(f"{i + 1}/{len(rows)} images", flush=True)
    model.head.forward = original

    result = {"images": len(rows), "weights": str(args.weights), "variants": {}}
    q = {key: summarize(c) for key, c in counts.items()}
    result["h0"] = {"quality": 100 * q[("h0", 0)]["quality"], **seam_summary(seams[("h0", 0)])}
    for v in variants:
        result["variants"][v] = {
            f"k{k}": {m: 100 * q[(v, k)][key] for m, key in (("quality", "quality"), ("iou", "road_iou"),
                                                             ("cldice", "cldice"), ("biou", "boundary_iou"))}
            for k in KS}
        for k in (1, 4):
            result["variants"][v][f"k{k}"].update(seam_summary(seams[(v, k)]))
    (args.out / "seams.json").write_text(json.dumps(result, indent=1))

    h = result["h0"]
    print(f"\n{len(rows)} images. H0 (K=0): quality {h['quality']:.2f}  jump ratio {h['jump_ratio']:.2f}  "
          f"holes on edge {h['holes_on_edge']:.0f}% ({h['holes']})  miss edge/centre "
          f"{h['miss_edge']:.1f}/{h['miss_centre']:.1f}%")
    print(f"{'variant':8s} {'K':>2s} {'quality':>8s} {'IoU':>6s} {'clDice':>7s} {'BIoU':>6s} "
          f"{'jump':>6s} {'holes':>6s} {'onEdge':>7s} {'missE':>6s} {'missC':>6s}")
    for v in variants:
        for k in KS:
            s = result["variants"][v][f"k{k}"]
            seam = (f"{s['jump_ratio']:6.2f} {s['holes']:6d} {s['holes_on_edge']:6.0f}% "
                    f"{s['miss_edge']:6.1f} {s['miss_centre']:6.1f}") if "jump_ratio" in s else ""
            print(f"{v:8s} {k:2d} {s['quality']:8.2f} {s['iou']:6.2f} {s['cldice']:7.2f} {s['biou']:6.2f} {seam}")
            if "hole_top" in s:
                print(f"{'':11s} holes at (row, col) mod 16, % of hole pixels: "
                      + ", ".join(f"({r},{c}) {pct}%" for r, c, pct in s["hole_top"]))
    print(f"wrote {args.out / 'seams.json'}")


if __name__ == "__main__":
    main()
