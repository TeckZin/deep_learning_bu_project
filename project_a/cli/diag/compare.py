"""Same-image comparison of several refiner runs (attempt11 K2b vs cap2 vs B0 d025).

Reads each run's examples/scores.csv (from jobs/examples.sh), joins them by image id, writes summary
statistics, picks image sets and draws one panel per image with one row per run, so the same image
can be compared across runs.

Panel: header row = image | truth | K=0 (H0, shared by all runs) | H0 road probability
       one row per run = K=1 | K=2 | K=4 errors | road probability at K=1
Error colors as in examples.py: white hit, red false road, blue missed, black background, gray no-data.

Run from project_a/cli:
  python .../compare.py --runs b0-d025=fdzeolla-attempt11-d025-s1 K2b=fdzeolla-attempt11-b0-k2str-s1 \
      cap2=fdzeolla-attempt11-b0-cap2-s1 --h0 H0 --out weights/compare_k2b_cap2_d025
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, ".")
from data import load_image
from evaluation import _labels
from examples import TILE, error_tile, load_model, prob_tile, run_image, truth_tile, _tile
from splits import DEFAULT_FOLDS, default_data_root, read_folds

KS = (1, 2, 4)


def read_scores(path):
    with open(path) as fh:
        return {r["id"]: {k: (v if k == "id" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)}


def stats(scores, names, base, other, min_road):
    """Catch-up vs real late fixes, `other` (capped run) against `base` (K2b), per-image quality."""
    ids = [i for i in scores[base] if scores[base][i]["road_frac"] >= min_road]
    b, o = scores[base], scores[other]
    mean = lambda f: float(np.mean([f(i) for i in ids]))
    out = {"images": len(ids), "means": {n: {f"q_k{k}": mean(lambda i, n=n, k=k: scores[n][i][f"q_k{k}"])
                                             for k in (0, 1, 2, 4)} for n in names}}
    late = sorted(ids, key=lambda i: o[i]["q_k4"] - o[i]["q_k1"], reverse=True)[:50]
    out[f"{other}_top50_late"] = {
        "mean_gain_k1_k4": float(np.mean([o[i]["q_k4"] - o[i]["q_k1"] for i in late])),
        f"{other}_k4_minus_{base}_k1": float(np.mean([o[i]["q_k4"] - b[i]["q_k1"] for i in late])),
        f"{other}_k4_minus_{base}_k4": float(np.mean([o[i]["q_k4"] - b[i]["q_k4"] for i in late])),
        f"{other}_k1_minus_{base}_k1": float(np.mean([o[i]["q_k1"] - b[i]["q_k1"] for i in late])),
    }
    d4 = [o[i]["q_k4"] - b[i]["q_k4"] for i in ids]
    out[f"{other}_vs_{base}_k4"] = {"wins_gt1": int(sum(d > 1 for d in d4)), "losses_gt1": int(sum(d < -1 for d in d4)),
                                    "mean": float(np.mean(d4))}
    # among images where the capped run wins at K=4 by > 1: did it already lead at K=1 or win in steps 2-4?
    wins = [i for i in ids if o[i]["q_k4"] - b[i]["q_k4"] > 1]
    out[f"{other}_wins_split"] = {
        "led_at_k1": int(sum(o[i]["q_k1"] >= b[i]["q_k1"] for i in wins)),
        "behind_at_k1": int(sum(o[i]["q_k1"] < b[i]["q_k1"] for i in wins)),
        "mean_gap_k1": float(np.mean([o[i]["q_k1"] - b[i]["q_k1"] for i in wins])) if wins else None,
        "mean_gap_k4": float(np.mean([o[i]["q_k4"] - b[i]["q_k4"] for i in wins])) if wins else None,
    }
    # per-step mean gain, both runs, all road images
    for n in (base, other):
        out[f"{n}_step_gains"] = {f"k{a}->k{c}": mean(lambda i, n=n, a=a, c=c: scores[n][i][f"q_k{c}"] - scores[n][i][f"q_k{a}"])
                                  for a, c in ((0, 1), (1, 2), (2, 4))}
    return out


def pick(scores, names, n, min_road, cap, k2b, b0):
    ids = [i for i in scores[k2b] if all(i in scores[r] for r in names) and scores[k2b][i]["road_frac"] >= min_road]
    s = scores
    top = lambda key, rev=True: sorted(ids, key=key, reverse=rev)[:n]
    return {
        "cap2_late": top(lambda i: s[cap][i]["q_k4"] - s[cap][i]["q_k1"]),
        "cap2_beats_k2b": top(lambda i: s[cap][i]["q_k4"] - s[k2b][i]["q_k4"]),
        "k2b_beats_cap2": top(lambda i: s[k2b][i]["q_k4"] - s[cap][i]["q_k4"]),
        "k2b_beats_b0": top(lambda i: s[k2b][i]["q_k4"] - s[b0][i]["q_k4"]),
        "b0_beats_k2b": top(lambda i: s[b0][i]["q_k4"] - s[k2b][i]["q_k4"]),
    }


def panel(image_id, image, labels, outs, scores, names):
    cap_h, head, label_w = 22, 30, 0
    rows = 1 + len(names)
    out = Image.new("RGB", (4 * TILE, head + rows * (TILE + cap_h)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    first = outs[names[0]]
    road = 100 * scores[names[0]][image_id]["road_frac"]
    d.text((8, 8), f"{image_id}   road {road:.1f}%   white hit / red false road / blue missed / gray no-data;"
                   "  probability: dark purple 0, yellow 1", fill=(0, 0, 0))
    img = _tile((255 * image[0].permute(1, 2, 0).numpy()).clip(0, 255).astype(np.uint8))
    tiles = [[(img, "image"), (truth_tile(labels), "truth"),
              (error_tile(first["k0"], labels), f"K=0 (H0, all runs)  q {scores[names[0]][image_id]['q_k0']:.1f}"),
              (prob_tile(first["k0"], labels), "H0 road probability")]]
    for n in names:
        r = scores[n][image_id]
        tiles.append([(error_tile(outs[n][f"k{k}"], labels), f"{n}  K={k}  q {r[f'q_k{k}']:.1f}") for k in KS]
                     + [(prob_tile(outs[n]["k1"], labels), f"{n}  road probability K=1")])
    for row, ts in enumerate(tiles):
        for col, (t, c) in enumerate(ts):
            x, y = col * TILE, head + row * (TILE + cap_h)
            d.text((x + 6, y + 4), c, fill=(0, 0, 0))
            out.paste(t, (x, y + cap_h))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="NAME=RUN_DIR (under weights/), in row order")
    p.add_argument("--h0", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--min-road", type=float, default=0.01)
    p.add_argument("--fold", type=int, default=0)
    args = p.parse_args()

    runs = dict(r.split("=", 1) for r in args.runs)
    names = list(runs)
    b0, k2b, cap = names  # row order: B0, K2b, cap2
    scores = {n: read_scores(f"weights/{d}/fold{args.fold}/examples/scores.csv") for n, d in runs.items()}
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {"cap2_vs_k2b": stats(scores, names, k2b, cap, args.min_road),
               "b0_vs_k2b": stats(scores, names, k2b, b0, args.min_road)}
    chosen = pick(scores, names, args.n, args.min_road, cap, k2b, b0)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "chosen.json").write_text(json.dumps(chosen, indent=1))
    # scores of every chosen image for every run, for the markdown tables
    keep = {i for ids in chosen.values() for i in ids}
    (args.out / "scores.json").write_text(json.dumps({n: {i: scores[n][i] for i in keep} for n in names}, indent=1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {n: load_model(Path(f"weights/{d}/fold{args.fold}/refiner_best.safetensors"), args.h0, device)
              for n, d in runs.items()}
    by_id = {r["id"]: r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.fold}
    for cat, ids in chosen.items():
        (args.out / cat).mkdir(exist_ok=True)
        for rank, i in enumerate(ids, 1):
            image = load_image(by_id[i]["image"])[None]
            outs = {n: run_image(m, b, image.to(device)) for n, (m, b) in models.items()}
            panel(i, image, _labels(by_id[i]), outs, scores, names).save(
                args.out / cat / f"{rank:02d}_{i.replace('/', '_')}.png")
        print(cat, ids, flush=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
