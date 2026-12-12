"""Per-step flip diagnostic (track K, docs/experiments/DatedDevelopmentPlans/loop_improvement_plan.md, step 1).

Is the loop IDLE (steps 2-4 change almost nothing) or REGRESSING (they fix some pixels and break others)?
For each transition K_a -> K_b in (0-1, 1-2, 2-3, 3-4, 4-6), pooled over the fold, split by domain:
  - fixed  (wrong at K_a, right at K_b) and broken (right -> wrong) pixels, as a share of valid pixels (ppm),
    by region: edge band (within 3 px of a true road edge, both sides = the BIoU band),
    road interior, background
  - true-skeleton coverage gained / lost (true skeleton pixels newly covered / uncovered: the clDice recall side)
  - predicted-skeleton pixels on / off road gained / lost (the clDice precision side)
  - activity: share of valid pixels whose probability moves by > 0.05, and mean |delta logit|
  - images whose IoU / BIoU / clDice drops by more than 1 point (per image)
plus the metrics per K. K=6 (past the trained K=4) shows whether the loop settles or drifts.

Run from project_a/cli:
  python .../flips.py --weights weights/RUN/fold0/refiner_best.safetensors --h0 H0 --out weights/RUN/fold0/flips
  [--stress-manifest weights/eval/val_fold0_stress/manifest.json]  [--max-images N]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion
from skimage.morphology import skeletonize

sys.path.insert(0, ".")
from common import load_manifest
from data import load_image
from evaluation import _labels
from examples import load_model
from metrics import SQUARE, Counts, image_counts, summarize
from splits import DEFAULT_FOLDS, default_data_root, read_folds

KS = (0, 1, 2, 3, 4, 6)
PAIRS = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6))
REGIONS = ("edge", "road_in", "bg")
METRICS = (("quality", "quality"), ("iou", "road_iou"), ("cldice", "cldice"), ("biou", "boundary_iou"))


@torch.no_grad()
def unroll(model, features, y0):
    state, y, out = model.initialize(features, y0), y0, {0: y0}
    for t in range(1, max(KS) + 1):
        state, y = model.step(features, state, y)
        if t in KS:
            out[t] = y
    return out


def regions(labels):
    valid = labels != 0
    truth = labels == 3
    band = binary_dilation(truth, SQUARE, iterations=3) & ~binary_erosion(truth, SQUARE, iterations=3,
                                                                           border_value=0)
    band &= valid
    return {"edge": band, "road_in": truth & ~band & valid, "bg": ~truth & ~band & valid}, valid, truth


def per_image_q(c):
    s = summarize(c)
    return {m: s[key] for m, key in METRICS}


def rows_for(args):
    sets = []
    rows = [r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.val_fold]
    rows = [r for r in rows if Path(r["image"]).exists() and Path(r["label"]).exists()]
    sets.append(("ordinary", rows[:args.max_images] if args.max_images else rows))
    if args.stress_manifest:
        srows = load_manifest(args.stress_manifest)
        sets.append(("stress", srows[:args.max_images] if args.max_images else srows))
    return sets


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--h0", type=Path, required=True)
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--stress-manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-images", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    model, base = load_model(args.weights, args.h0, device)
    args.out.mkdir(parents=True, exist_ok=True)

    res = {"weights": str(args.weights), "sets": {}}
    for set_name, rows in rows_for(args):
        acc = defaultdict(float)                 # (domain, key) -> pooled count
        counts = defaultdict(Counts)             # (domain, K) -> Counts
        drops = defaultdict(int)                 # (domain, pair, metric) -> images dropping > 1 point
        for i, r in enumerate(rows):
            image, labels = load_image(r["image"])[None].to(device), _labels(r)
            features, y0 = base(image)
            outs = unroll(model, features, y0)
            reg, valid, truth = regions(labels)
            sk_true = skeletonize(truth, method="zhang") & valid
            logit = {k: y.float()[0, 0].cpu().numpy() for k, y in outs.items()}
            pred = {k: (v >= 0) & valid for k, v in logit.items()}            # p >= 0.5
            sk_pred = {k: skeletonize(m, method="zhang") for k, m in pred.items()}
            q = {}
            for k in KS:
                c = image_counts((pred[k]).astype(np.float32), labels)
                q[k] = per_image_q(c)
                for dom in ("all", r["domain"]):
                    counts[(dom, k)] += c
            for dom in ("all", r["domain"]):
                acc[(dom, "valid")] += valid.sum()
                acc[(dom, "images")] += 1
                acc[(dom, "sk_true")] += sk_true.sum()
                for name in REGIONS:
                    acc[(dom, f"n_{name}")] += reg[name].sum()
            for a, b in PAIRS:
                key = f"{a}-{b}"
                right_a, right_b = pred[a] == truth, pred[b] == truth
                fixed, broken = ~right_a & right_b & valid, right_a & ~right_b & valid
                dprob = np.abs(1 / (1 + np.exp(-logit[b])) - 1 / (1 + np.exp(-logit[a])))
                vals = {
                    "sk_gain": (sk_true & ~pred[a] & pred[b]).sum(),
                    "sk_loss": (sk_true & pred[a] & ~pred[b]).sum(),
                    "psk_on_gain": (sk_pred[b] & ~sk_pred[a] & truth).sum(),
                    "psk_off_gain": (sk_pred[b] & ~sk_pred[a] & ~truth & valid).sum(),
                    "psk_on_loss": (sk_pred[a] & ~sk_pred[b] & truth).sum(),
                    "psk_off_loss": (sk_pred[a] & ~sk_pred[b] & ~truth & valid).sum(),
                    "moved": ((dprob > 0.05) & valid).sum(),
                    "abs_dlogit": np.abs(logit[b] - logit[a])[valid].sum(),
                }
                for name in REGIONS:
                    vals[f"fixed_{name}"] = (fixed & reg[name]).sum()
                    vals[f"broken_{name}"] = (broken & reg[name]).sum()
                for dom in ("all", r["domain"]):
                    for k2, v in vals.items():
                        acc[(dom, f"{key}:{k2}")] += float(v)
                    if truth.any():
                        for m in ("iou", "cldice", "biou"):
                            if q[b][m] < q[a][m] - 0.01:
                                drops[(dom, key, m)] += 1
            if (i + 1) % 100 == 0 or i + 1 == len(rows):
                print(f"{set_name}: {i + 1}/{len(rows)} images", flush=True)

        out = {}
        for dom in ("all", "urban", "rural"):
            if acc[(dom, "valid")] == 0:
                continue
            nv = acc[(dom, "valid")]
            d = {"images": int(acc[(dom, "images")]),
                 "metrics": {f"K{k}": {m: round(100 * summarize(counts[(dom, k)])[key], 3) for m, key in METRICS}
                             for k in KS},
                 "transitions": {}}
            for a, b in PAIRS:
                key = f"{a}-{b}"
                g = lambda n: acc[(dom, f"{key}:{n}")]
                t = {"moved_pct": round(100 * g("moved") / nv, 3),
                     "mean_abs_dlogit": round(g("abs_dlogit") / nv, 4)}
                for name in REGIONS:
                    t[f"fixed_{name}_ppm"] = round(1e6 * g(f"fixed_{name}") / nv, 1)
                    t[f"broken_{name}_ppm"] = round(1e6 * g(f"broken_{name}") / nv, 1)
                t["fixed_ppm"] = round(sum(t[f"fixed_{n}_ppm"] for n in REGIONS), 1)
                t["broken_ppm"] = round(sum(t[f"broken_{n}_ppm"] for n in REGIONS), 1)
                t["skel_cov_gain_pct"] = round(100 * g("sk_gain") / max(acc[(dom, "sk_true")], 1), 3)
                t["skel_cov_loss_pct"] = round(100 * g("sk_loss") / max(acc[(dom, "sk_true")], 1), 3)
                for n in ("psk_on_gain", "psk_off_gain", "psk_on_loss", "psk_off_loss"):
                    t[n] = int(g(n))
                for m in ("iou", "cldice", "biou"):
                    t[f"img_drop_{m}"] = drops[(dom, key, m)]
                d["transitions"][key] = t
            out[dom] = d
        res["sets"][set_name] = out

    (args.out / "flips.json").write_text(json.dumps(res, indent=1))
    print(f"\n{args.weights}")
    for set_name, out in res["sets"].items():
        for dom, d in out.items():
            print(f"\n[{set_name} / {dom}] {d['images']} images")
            print("  " + " | ".join(f"{k} Q {v['quality']:.2f} IoU {v['iou']:.2f} cl {v['cldice']:.2f} "
                                    f"B {v['biou']:.2f}" for k, v in d["metrics"].items()))
            print("  trans  moved%  |dy|    fixed(ppm) edge/in/bg       broken(ppm) edge/in/bg      "
                  "skel cov +%/-%   pred-skel on+/off+/on-/off-   imgs drop IoU/cl/B")
            for key, t in d["transitions"].items():
                print(f"  {key:5s} {t['moved_pct']:6.2f}  {t['mean_abs_dlogit']:.3f}  "
                      f"{t['fixed_ppm']:7.0f} {t['fixed_edge_ppm']:6.0f}/{t['fixed_road_in_ppm']:5.0f}/"
                      f"{t['fixed_bg_ppm']:5.0f}  {t['broken_ppm']:7.0f} {t['broken_edge_ppm']:6.0f}/"
                      f"{t['broken_road_in_ppm']:5.0f}/{t['broken_bg_ppm']:5.0f}  "
                      f"{t['skel_cov_gain_pct']:.2f}/{t['skel_cov_loss_pct']:.2f}  "
                      f"{t['psk_on_gain']}/{t['psk_off_gain']}/{t['psk_on_loss']}/{t['psk_off_loss']}  "
                      f"{t['img_drop_iou']}/{t['img_drop_cldice']}/{t['img_drop_biou']}")


if __name__ == "__main__":
    main()
