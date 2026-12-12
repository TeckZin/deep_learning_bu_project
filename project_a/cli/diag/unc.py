"""Can an uncertainty-picked pixel budget find the errors? (K7 go/no-go, docs/experiments/DatedDevelopmentPlans/loop_improvement_plan.md)

Per K in (0, 1, 2, 3, 4), pooled over the fold (ordinary, and stress with --stress-manifest), split by domain:
  - errors: wrong pixels at p >= 0.5 (valid only); share that are confidently wrong (p < 0.1 or > 0.9) and in
    the edge band (within 3 px of a true road edge)
  - uncertainty budget: per image the f% valid pixels with the smallest |logit| (f = 1, 2, 5, 10):
    recall = share of all errors inside the set, precision = error rate inside the set, edge recall = share of
    edge-band errors inside it
  - predicted-edge band of radius r (1, 2, 3 px around the predicted road boundary): its size (% of valid pixels),
    recall and precision, for comparison at a similar budget
  - set change: overlap of the 2% uncertainty set between consecutive K (1 = the same pixels every step)

Run from project_a/cli:
  python .../unc.py --weights weights/RUN/fold0/refiner_best.safetensors --h0 H0 --out weights/RUN/fold0/unc
  [--stress-manifest weights/eval/val_fold0_stress/manifest.json] [--max-images N]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.insert(0, ".")
from common import load_manifest
from data import load_image
from evaluation import _labels
from examples import load_model
from metrics import SQUARE
from splits import DEFAULT_FOLDS, default_data_root, read_folds

KS = (0, 1, 2, 3, 4)
BUDGETS = (0.01, 0.02, 0.05, 0.10)
RADII = (1, 2, 3)
OVERLAP_BUDGET = 0.02


@torch.no_grad()
def unroll(model, features, y0):
    state, y, out = model.initialize(features, y0), y0, {0: y0}
    for t in range(1, max(KS) + 1):
        state, y = model.step(features, state, y)
        out[t] = y
    return out


def band(mask, r, valid):
    return (binary_dilation(mask, SQUARE, iterations=r) & ~binary_erosion(mask, SQUARE, iterations=r,
                                                                          border_value=0)) & valid


def smallest(values, n):
    """Indices of the n smallest values (flat)."""
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.argpartition(values, n - 1)[:n]


def rows_for(args):
    rows = [r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.val_fold]
    rows = [r for r in rows if Path(r["image"]).exists() and Path(r["label"]).exists()]
    sets = [("ordinary", rows[:args.max_images] if args.max_images else rows)]
    if args.stress_manifest:
        s = load_manifest(args.stress_manifest)
        sets.append(("stress", s[:args.max_images] if args.max_images else s))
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
        acc = defaultdict(float)                                  # (domain, key) -> pooled count
        for i, r in enumerate(rows):
            image, labels = load_image(r["image"])[None].to(device), _labels(r)
            features, y0 = base(image)
            outs = unroll(model, features, y0)
            valid = labels != 0
            truth = labels == 3
            edge_true = band(truth, 3, valid)
            vidx = np.flatnonzero(valid)
            nv = vidx.size
            prev_set = None
            for k in KS:
                logit = outs[k].float()[0, 0].cpu().numpy()
                pred = (logit >= 0) & valid
                wrong = (pred != truth) & valid
                prob = 1 / (1 + np.exp(-logit))
                vals = {"valid": nv, "wrong": wrong.sum(), "wrong_edge": (wrong & edge_true).sum(),
                        "wrong_conf": (wrong & ((prob < 0.1) | (prob > 0.9))).sum()}
                absl = np.abs(logit).ravel()[vidx]
                wv, ev = wrong.ravel()[vidx], (wrong & edge_true).ravel()[vidx]
                for f in BUDGETS:
                    sel = smallest(absl, int(f * nv))
                    vals[f"u{f}_n"] = sel.size
                    vals[f"u{f}_hit"] = wv[sel].sum()
                    vals[f"u{f}_hit_edge"] = ev[sel].sum()
                    if f == OVERLAP_BUDGET:
                        cur = set(vidx[sel].tolist())
                        if prev_set is not None and cur:
                            vals["overlap_num"] = len(cur & prev_set)
                            vals["overlap_den"] = len(cur)
                        prev_set = cur
                for rad in RADII:
                    b = band(pred, rad, valid)
                    vals[f"e{rad}_n"], vals[f"e{rad}_hit"] = b.sum(), (wrong & b).sum()
                for dom in ("all", r["domain"]):
                    for key, v in vals.items():
                        acc[(dom, k, key)] += float(v)
            if (i + 1) % 100 == 0 or i + 1 == len(rows):
                print(f"{set_name}: {i + 1}/{len(rows)} images", flush=True)

        out = {}
        for dom in ("all", "urban", "rural"):
            if acc[(dom, 0, "valid")] == 0:
                continue
            d = {}
            for k in KS:
                g = lambda key: acc[(dom, k, key)]
                div = lambda a, b: round(100 * a / b, 2) if b else None
                e = {"error_pct": div(g("wrong"), g("valid")), "conf_wrong_share": div(g("wrong_conf"), g("wrong")),
                     "edge_share": div(g("wrong_edge"), g("wrong"))}
                for f in BUDGETS:
                    e[f"unc{int(100 * f)}"] = {"recall": div(g(f"u{f}_hit"), g("wrong")),
                                              "precision": div(g(f"u{f}_hit"), g(f"u{f}_n")),
                                              "edge_recall": div(g(f"u{f}_hit_edge"), g("wrong_edge"))}
                for rad in RADII:
                    e[f"edge_band_r{rad}"] = {"size_pct": div(g(f"e{rad}_n"), g("valid")),
                                             "recall": div(g(f"e{rad}_hit"), g("wrong")),
                                             "precision": div(g(f"e{rad}_hit"), g(f"e{rad}_n"))}
                if k > 0:
                    e["unc2_overlap_with_prev"] = div(g("overlap_num"), g("overlap_den"))
                d[f"K{k}"] = e
            out[dom] = d
        res["sets"][set_name] = out

    (args.out / "unc.json").write_text(json.dumps(res, indent=1))
    print(f"\n{args.weights}")
    for set_name, out in res["sets"].items():
        for dom, d in out.items():
            print(f"\n[{set_name} / {dom}]")
            for k, e in d.items():
                u = "  ".join(f"u{n}% R {e[f'unc{n}']['recall']} P {e[f'unc{n}']['precision']} eR {e[f'unc{n}']['edge_recall']}"
                              for n in (1, 2, 5, 10))
                b = "  ".join(f"r{rad} size {e[f'edge_band_r{rad}']['size_pct']}% R {e[f'edge_band_r{rad}']['recall']} "
                              f"P {e[f'edge_band_r{rad}']['precision']}" for rad in RADII)
                print(f"  {k}: err {e['error_pct']}%  conf-wrong {e['conf_wrong_share']}%  edge {e['edge_share']}%  "
                      f"overlap {e.get('unc2_overlap_with_prev', '-')}%")
                print(f"      {u}")
                print(f"      {b}")


if __name__ == "__main__":
    main()
