"""Same-image comparison of N refiner runs (generic version of compare.py, which is fixed to B0 / K2b / cap2).

Reads each run's examples/scores.csv (from jobs/examples.sh), joins them by image id, writes summary statistics,
picks image sets and draws one panel per image with one row per run, so the same image can be compared across runs.
The first run is the base. For every other run X the image sets are:
  X_late        largest K1 -> K4 gain of X (where its steps 2-4 matter most)
  X_beats_BASE  largest K4 lead of X over the base
  BASE_beats_X  largest K4 lead of the base over X

Panel: header row = image | truth | K=0 (H0, shared by all runs) | H0 road probability
       one row per run = K=1 | K=2 | K=4 errors | road probability at K=4
Error colors as in examples.py: white hit, red false road, blue missed, black background, gray no-data.

On SCC, from project_a/cli (GPU job, e.g. via diag/run_diag.sh):
  python .../compare_runs.py --runs T2=fdzeolla-attempt11-k2b-t2-e80 K2b80=fdzeolla-attempt11-k2b-e80 \
      unetmid=fdzeolla-attempt11-k2b-unetmid-e80 --h0 H0 --out weights/compare_e80
A run may name its weights file: NAME=RUN_DIR:refiner_ema (default refiner_best).
Without --h0 each run uses its own H0 (run.json eval_h0); the header K=0 tiles are then the base run's H0.
With --scores-root DIR, per-image scores come from DIR/<NAME>/scores.csv (written by diag/reeval.py) instead of
each run's examples/scores.csv, so runs without an examples.sh job can be compared.

Locally, to build the repo gallery from the copied --out folder (no model, no GPU):
  python diag/compare_runs.py --share-from OUT --share ../../docs/experiments/<name> --title "..."
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

KS = (1, 2, 4)
SHARE_QUALITY = 88


def read_scores(path):
    with open(path) as fh:
        return {r["id"]: {k: (v if k == "id" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)}


def common_ids(scores, names, min_road):
    base = names[0]
    return [i for i in scores[base] if all(i in scores[n] for n in names) and scores[base][i]["road_frac"] >= min_road]


def stats(scores, names, min_road):
    """Per-run means and step gains; per non-base run: K4 wins/losses vs the base and whether wins come from K1."""
    ids = common_ids(scores, names, min_road)
    mean = lambda f: float(np.mean([f(i) for i in ids]))
    base = names[0]
    out = {"images": len(ids), "base": base, "runs": {}}
    for n in names:
        s = scores[n]
        out["runs"][n] = {
            "means": {f"q_k{k}": mean(lambda i, k=k: s[i][f"q_k{k}"]) for k in (0, 1, 2, 4)}
                     | {f"{m}_k4": mean(lambda i, m=m: s[i][f"{m}_k4"]) for m in ("iou", "cldice", "biou")},
            "step_gains": {f"k{a}->k{c}": mean(lambda i, a=a, c=c: s[i][f"q_k{c}"] - s[i][f"q_k{a}"])
                           for a, c in ((0, 1), (1, 2), (2, 4))},
        }
    b = scores[base]
    for n in names[1:]:
        o = scores[n]
        d4 = [o[i]["q_k4"] - b[i]["q_k4"] for i in ids]
        wins = [i for i in ids if o[i]["q_k4"] - b[i]["q_k4"] > 1]
        losses = [i for i in ids if o[i]["q_k4"] - b[i]["q_k4"] < -1]
        split = lambda sel: {
            "count": len(sel),
            "already_at_k1": int(sum((o[i]["q_k1"] - b[i]["q_k1"]) * np.sign(o[i]["q_k4"] - b[i]["q_k4"]) > 0 for i in sel)),
            "mean_gap_k1": float(np.mean([o[i]["q_k1"] - b[i]["q_k1"] for i in sel])) if sel else None,
            "mean_gap_k4": float(np.mean([o[i]["q_k4"] - b[i]["q_k4"] for i in sel])) if sel else None,
        }
        out[f"{n}_vs_{base}"] = {"mean_k4": float(np.mean(d4)), "wins_gt1": split(wins), "losses_gt1": split(losses),
                                 "urban_mean_k4": _domain_mean(ids, o, b, "urban"),
                                 "rural_mean_k4": _domain_mean(ids, o, b, "rural")}
    return out


def _domain_mean(ids, o, b, domain):
    sel = [i for i in ids if i.startswith(domain)]
    return float(np.mean([o[i]["q_k4"] - b[i]["q_k4"] for i in sel])) if sel else None


def pick(scores, names, n, min_road):
    ids = common_ids(scores, names, min_road)
    s, base = scores, names[0]
    top = lambda key: sorted(ids, key=key, reverse=True)[:n]
    chosen = {}
    for x in names[1:]:
        chosen[f"{x}_late"] = top(lambda i, x=x: s[x][i]["q_k4"] - s[x][i]["q_k1"])
        chosen[f"{x}_beats_{base}"] = top(lambda i, x=x: s[x][i]["q_k4"] - s[base][i]["q_k4"])
        chosen[f"{base}_beats_{x}"] = top(lambda i, x=x: s[base][i]["q_k4"] - s[x][i]["q_k4"])
    chosen[f"{base}_late"] = top(lambda i: s[base][i]["q_k4"] - s[base][i]["q_k1"])
    return chosen


def panel(image_id, image, labels, outs, scores, names, tiles_fn):
    TILE, error_tile, prob_tile, truth_tile, _tile = tiles_fn
    cap_h, head = 22, 30
    rows = 1 + len(names)
    out = Image.new("RGB", (4 * TILE, head + rows * (TILE + cap_h)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    first = outs[names[0]]
    road = 100 * scores[names[0]][image_id]["road_frac"]
    d.text((8, 8), f"{image_id}   road {road:.1f}%   white hit / red false road / blue missed / gray no-data;"
                   "  probability: dark purple 0, yellow 1", fill=(0, 0, 0))
    img = _tile((255 * image[0].permute(1, 2, 0).numpy()).clip(0, 255).astype(np.uint8))
    tiles = [[(img, "image"), (truth_tile(labels), "truth"),
              (error_tile(first["k0"], labels), f"K=0 (H0 of {names[0]})  q {scores[names[0]][image_id]['q_k0']:.1f}"),
              (prob_tile(first["k0"], labels), "H0 road probability")]]
    for n in names:
        r = scores[n][image_id]
        tiles.append([(error_tile(outs[n][f"k{k}"], labels), f"{n}  K={k}  q {r[f'q_k{k}']:.1f}") for k in KS]
                     + [(prob_tile(outs[n]["k4"], labels), f"{n}  road probability K=4")])
    for row, ts in enumerate(tiles):
        for col, (t, c) in enumerate(ts):
            x, y = col * TILE, head + row * (TILE + cap_h)
            d.text((x + 6, y + 4), c, fill=(0, 0, 0))
            out.paste(t, (x, y + cap_h))
    return out


def _name(rank, image_id):
    return f"{rank:02d}_{image_id.replace('/', '_')}"


def describe(cat, base):
    if cat.endswith("_late"):
        return f"Largest K=1 -> K=4 gain of {cat[:-5]} (where its steps 2-4 matter most)."
    a, b = cat.split("_beats_")
    return f"Largest K=4 lead of {a} over {b}, per image."


def share(src, dest, title):
    """Repo gallery (README.md + JPEGs) from the --out folder of a SCC run. PIL only."""
    summary = json.loads((src / "summary.json").read_text())
    chosen = json.loads((src / "chosen.json").read_text())
    scores = json.loads((src / "scores.json").read_text())
    runs = json.loads((src / "runs.json").read_text())
    names, base = list(runs), summary["base"]
    dest.mkdir(parents=True, exist_ok=True)
    lines = [f"# Same images, {len(names)} runs: {title}", "",
             "Made by `project_a/cli/diag/compare_runs.py` from each run's `examples/scores.csv` (per-image quality at "
             f"K=0/1/2/4, 839 fold-0 images). Statistics use the {summary['images']} images with at least 1% road. "
             "Per-image means, so they differ from the pixel-pooled fold metric.", "",
             "| Name | Run (weights) |", "|---|---|"]
    lines += [f"| {n} | `{runs[n]}` |" for n in names]
    lines += ["", "## Numbers", "",
              "| Run | K=0 | K=1 | K=2 | K=4 | K1->K2 | K2->K4 | IoU K4 | clDice K4 | BIoU K4 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = summary["runs"][n]
        m, g = r["means"], r["step_gains"]
        lines.append(f"| {n} | {m['q_k0']:.2f} | {m['q_k1']:.2f} | {m['q_k2']:.2f} | {m['q_k4']:.2f} | "
                     f"{g['k1->k2']:+.2f} | {g['k2->k4']:+.2f} | {m['iou_k4']:.2f} | {m['cldice_k4']:.2f} | {m['biou_k4']:.2f} |")
    lines += ["", f"Against the base ({base}), per image at K=4. 'At K1 already' = of those images, how many already had "
              "the same sign of difference at K=1 (a lead from step 1, not from steps 2-4).", "",
              "| Run | Mean K4 diff | Urban | Rural | Wins > 1 (at K1 already) | Losses > 1 (at K1 already) |",
              "|---|---|---|---|---|---|"]
    for n in names[1:]:
        c = summary[f"{n}_vs_{base}"]
        w, l = c["wins_gt1"], c["losses_gt1"]
        lines.append(f"| {n} | {c['mean_k4']:+.2f} | {c['urban_mean_k4']:+.2f} | {c['rural_mean_k4']:+.2f} | "
                     f"{w['count']} ({w['already_at_k1']}) | {l['count']} ({l['already_at_k1']}) |")
    lines += ["", "Panels: top row = image, truth, H0 (K=0) errors, H0 probability; one row per run = K=1, K=2, K=4 "
              "errors and the K=4 road probability. White = hit, red = false road, blue = missed, gray = no-data.", "",
              "Categories: " + ", ".join(f"[{c}](#{c.lower()})" for c in chosen), ""]
    for cat, ids in chosen.items():
        (dest / cat).mkdir(exist_ok=True)
        lines += [f"## {cat}", "", describe(cat, base), "",
                  "| # | Image | " + " | ".join(f"{n} K1 / K4" for n in names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for rank, i in enumerate(ids, 1):
            Image.open(src / cat / f"{_name(rank, i)}.png").convert("RGB").save(
                dest / cat / f"{_name(rank, i)}.jpg", quality=SHARE_QUALITY, optimize=True)
            cells = " | ".join(f"{scores[n][i]['q_k1']:.1f} / {scores[n][i]['q_k4']:.1f}" for n in names)
            lines.append(f"| {rank} | [{i}]({cat}/{_name(rank, i)}.jpg) | {cells} |")
        lines.append("")
        for rank, i in enumerate(ids, 1):
            lines += [f"**{rank}. {i}**", "", f"![{i}]({cat}/{_name(rank, i)}.jpg)", ""]
    (dest / "README.md").write_text("\n".join(lines))
    print(f"shared gallery: {dest}/README.md")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", help="NAME=RUN_DIR[:WEIGHTS_STEM] (under weights/), base first")
    p.add_argument("--h0", type=Path, help="one H0 for all runs (default: each run's run.json eval_h0)")
    p.add_argument("--scores-root", type=Path, help="read DIR/<NAME>/scores.csv (diag/reeval.py) instead of examples/")
    p.add_argument("--out", type=Path)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--min-road", type=float, default=0.01)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--share-from", type=Path, help="build the repo gallery from this --out folder and exit")
    p.add_argument("--share", type=Path)
    p.add_argument("--title", default="")
    args = p.parse_args()
    if args.share_from:
        share(args.share_from, args.share, args.title)
        return
    if not (args.runs and args.out):
        p.error("--runs and --out are required unless --share-from")

    import torch
    sys.path.insert(0, ".")
    from data import load_image
    from evaluation import _labels
    from examples import TILE, _tile, error_tile, load_model, prob_tile, run_image, truth_tile
    from splits import DEFAULT_FOLDS, default_data_root, read_folds

    runs = {}
    for r in args.runs:
        name, spec = r.split("=", 1)
        d, _, stem = spec.partition(":")
        runs[name] = (d, stem or "refiner_best")
    names = list(runs)
    scores = {n: read_scores(args.scores_root / n / "scores.csv" if args.scores_root
                             else f"weights/{d}/fold{args.fold}/examples/scores.csv") for n, (d, _) in runs.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    summary = stats(scores, names, args.min_road)
    chosen = pick(scores, names, args.n, args.min_road)
    keep = {i for ids in chosen.values() for i in ids}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "chosen.json").write_text(json.dumps(chosen, indent=1))
    (args.out / "scores.json").write_text(json.dumps({n: {i: scores[n][i] for i in keep} for n in names}, indent=1))
    (args.out / "runs.json").write_text(json.dumps({n: f"{d}/{stem}" for n, (d, stem) in runs.items()}, indent=1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def h0_of(d):
        return args.h0 or Path(json.loads(Path(f"weights/{d}/fold{args.fold}/run.json").read_text())["eval_h0"])
    models = {n: load_model(Path(f"weights/{d}/fold{args.fold}/{stem}.safetensors"), h0_of(d), device)
              for n, (d, stem) in runs.items()}
    by_id = {r["id"]: r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.fold}
    tiles_fn = (TILE, error_tile, prob_tile, truth_tile, _tile)
    for cat, ids in chosen.items():
        (args.out / cat).mkdir(exist_ok=True)
        for rank, i in enumerate(ids, 1):
            image = load_image(by_id[i]["image"])[None]
            outs = {n: run_image(m, b, image.to(device)) for n, (m, b) in models.items()}
            panel(i, image, _labels(by_id[i]), outs, scores, names, tiles_fn).save(args.out / cat / f"{_name(rank, i)}.png")
        print(cat, ids, flush=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
