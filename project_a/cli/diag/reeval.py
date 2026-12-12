"""G1: re-evaluate finished runs with ONE evaluator, for the presentation waterfall.

docs/experiments/DatedDevelopmentPlans/presentation_plan.md §4. Older runs logged different things (attempt7/attempt10: K4 only, no stress
set), so their history.csv rows are not comparable to later ones. This scores every checkpoint the same way:

  ordinary fold-<k> val tiles: K = 0, 1, 2, 4, 8 -> quality, IoU, clDice, BIoU (pixel-pooled, like train.py)
  stress copy (--stress-manifest): K = 0, 1, 2, 4
  score = .2 K1 + .2 K2 + .4 K4 + .2 stress K4 (metrics.leaderboard_score)
  loop checks (12): IoU, clDice and BIoU must not drop at K1->K2 and K2->K4, on ordinary and stress tiles
  holes: small enclosed non-road components (<= seams.HOLE_MAX px, not touching the border), summed over tiles

Each run uses its own H0 (run.json eval_h0), so K0 differs between ViT-S and ViT-L runs.
Per run it also writes OUT/<NAME>/scores.csv in the examples.py format (q_k0..q_k4, iou/cldice/biou_k4,
road_frac) so diag/compare_runs.py --scores-root OUT can draw same-image panels without rescoring (G2).

On SCC, from project_a/cli:
  qsub -l h_rt=06:00:00 -N reeval .../diag/run_diag.sh reeval.py --out weights/reeval \
      --runs a7=fdzeolla-attempt10-arch7 a10=fdzeolla-attempt10 ...
NAME=RUN_DIR[:WEIGHTS_STEM] (default refiner_best). Results: OUT/summary.json (updated after every run), OUT/table.md.
Runs already in OUT/summary.json are skipped, so a resubmitted job continues.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ORD_KS = (0, 1, 2, 4, 8)
STRESS_KS = (0, 1, 2, 4)
METRICS = (("quality", "quality"), ("iou", "road_iou"), ("cldice", "cldice"), ("biou", "boundary_iou"))


def count_holes(pred, hole_max):
    """Small enclosed non-road components of a boolean road mask (same definition as seams.seam_sums)."""
    comp, _ = ndimage.label(~pred)
    sizes = np.bincount(comp.ravel())
    small = sizes <= hole_max
    small[0] = False
    small[np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))] = False
    return int(small.sum())


def loop_checks(ordinary, stress):
    """{name: delta} for the 12 checks; a check passes when delta >= 0."""
    out = {}
    for set_name, res in (("ord", ordinary), ("stress", stress)):
        for m in ("iou", "cldice", "biou"):
            for a, b in ((1, 2), (2, 4)):
                out[f"{set_name}_{m}_k{a}k{b}"] = res[f"k{b}"][m] - res[f"k{a}"][m]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="NAME=RUN_DIR[:WEIGHTS_STEM] (under weights/)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--stress-manifest", type=Path, default=Path("weights/eval/val_fold0_stress/manifest.json"))
    p.add_argument("--max-images", type=int, help="smoke test: first N tiles of each set")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import torch
    sys.path.insert(0, ".")
    from common import load_manifest
    from data import load_image
    from evaluation import _labels
    from examples import load_model
    from metrics import Counts, image_counts, leaderboard_score, summarize
    from seams import HOLE_MAX
    from splits import DEFAULT_FOLDS, default_data_root, read_folds

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ordinary = [r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.fold]
    stress = load_manifest(args.stress_manifest)
    if args.max_images:
        ordinary, stress = ordinary[:args.max_images], stress[:args.max_images]
    print(f"{len(ordinary)} ordinary and {len(stress)} stress tiles, device {device}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    @torch.no_grad()
    def unroll(model, base, image, ks):
        features, y0 = base(image)
        out = {0: y0}
        state, y = model.initialize(features, y0), y0
        for t in range(1, max(ks) + 1):
            state, y = model.step(features, state, y)
            if t in ks:
                out[t] = y
        return {k: torch.sigmoid(v.float())[0, 0].cpu().numpy() for k, v in out.items()}

    for spec in args.runs:
        name, rest = spec.split("=", 1)
        run_dir, _, stem = rest.partition(":")
        stem = stem or "refiner_best"
        if name in summary:
            print(f"{name}: already in {summary_path}, skipped", flush=True)
            continue
        folder = Path("weights") / run_dir / f"fold{args.fold}"
        h0 = json.loads((folder / "run.json").read_text())["eval_h0"]
        model, base = load_model(folder / f"{stem}.safetensors", Path(h0), device)
        model.eval()

        totals = {k: Counts() for k in ORD_KS}
        holes = {k: 0 for k in ORD_KS}
        rows = []
        for i, r in enumerate(ordinary):
            labels = _labels(r)
            probs = unroll(model, base, load_image(r["image"])[None].to(device), ORD_KS)
            valid = labels != 0
            row = {"id": r["id"]}
            for k in ORD_KS:
                c = image_counts(probs[k], labels)
                totals[k] = totals[k] + c
                holes[k] += count_holes((probs[k] >= 0.5) & valid, HOLE_MAX)
                if k <= 4:
                    s = summarize(c)
                    row[f"q_k{k}"] = 100 * s["quality"]
                    if k in (0, 4):
                        row.update({f"{m}_k{k}": 100 * s[key] for m, key in METRICS[1:]})
            row["road_frac"] = float(((labels == 3) & valid).sum() / max(valid.sum(), 1))
            rows.append(row)
            if (i + 1) % 200 == 0:
                print(f"  {name}: {i + 1}/{len(ordinary)} ordinary", flush=True)

        s_totals = {k: Counts() for k in STRESS_KS}
        for r in stress:
            labels = _labels(r)
            probs = unroll(model, base, load_image(r["image"])[None].to(device), STRESS_KS)
            for k in STRESS_KS:
                s_totals[k] = s_totals[k] + image_counts(probs[k], labels)

        def pooled(t):
            return {f"k{k}": {m: 100 * summarize(c)[key] for m, key in METRICS} for k, c in t.items()}

        ordr, stres = pooled(totals), pooled(s_totals)
        checks = loop_checks(ordr, stres)
        q = lambda res, k: res[f"k{k}"]["quality"] / 100
        summary[name] = {
            "run": f"{run_dir}/{stem}", "eval_h0": h0, "tiles": len(ordinary), "stress_tiles": len(stress),
            "score": leaderboard_score(q(ordr, 1), q(ordr, 2), q(ordr, 4), q(stres, 4)),
            "ordinary": ordr, "stress": stres, "holes": {f"k{k}": v for k, v in holes.items()},
            "loop_checks": checks, "loop_checks_passed": sum(d >= 0 for d in checks.values()),
        }
        sub = args.out / name
        sub.mkdir(exist_ok=True)
        with (sub / "scores.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        summary_path.write_text(json.dumps(summary, indent=1))
        e = summary[name]
        print(f"{name}: score {e['score']:.2f}  K0/1/2/4/8 "
              + "/".join(f"{ordr[f'k{k}']['quality']:.2f}" for k in ORD_KS)
              + f"  stress K4 {stres['k4']['quality']:.2f}  loop {e['loop_checks_passed']}/12"
              + f"  holes K1/K4 {holes[1]}/{holes[4]}", flush=True)
        del model, base
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_table(summary, args.out / "table.md")


def write_table(summary, path):
    lines = ["| Name | Run | Score | K0 | K1 | K2 | K4 | K8 | K4-K1 | IoU K4 | clDice K4 | BIoU K4 | Stress K4 "
             "| Loop checks | Holes K1 / K4 |", "|" + "---|" * 15]
    for n, e in summary.items():
        o = e["ordinary"]
        lines.append(f"| {n} | `{e['run']}` | {e['score']:.2f} | "
                     + " | ".join(f"{o[f'k{k}']['quality']:.2f}" for k in ORD_KS)
                     + f" | {o['k4']['quality'] - o['k1']['quality']:+.2f} | {o['k4']['iou']:.2f} | "
                     f"{o['k4']['cldice']:.2f} | {o['k4']['biou']:.2f} | {e['stress']['k4']['quality']:.2f} | "
                     f"{e['loop_checks_passed']}/12 | {e['holes']['k1']} / {e['holes']['k4']} |")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
