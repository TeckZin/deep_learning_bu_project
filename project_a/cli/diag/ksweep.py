"""Handout "Required comparisons" 1, 2 and 5 for one checkpoint (docs/experiments/DatedDevelopmentPlans/presentation_plan.md §9).

For every K = 0..8 on the ordinary fold-<k> tiles and the stress copy:
  quality / IoU / clDice / BIoU, pooled overall, per domain (urban/rural) and per stress family
  (shadow/occlusion/blur from the manifest's corruption kind)
Interventions (handout item 2), K = 1..8, same tiles:
  reset   z re-initialized from (x, y0) before every step (mask feedback kept)
  nofb    the step always receives y0 instead of y_t (state kept)
Optional (--interventions, image.cond=spade only; frozen weights, so they show reliance, not necessity):
  spade_frozen  the image CNN's SPADE state is always the step-1 state (y0, z0), so E stays at its step-1 value;
                tokens, head and z still see the current y_t, z_t
  spade_off     SPADE conditioning removed (gamma = beta = 0, the zero-init starting point = image.cond none)
Cost (handout: "plot each component against K and measured time"; latency, inference peak memory):
  wall time to reach y_K per tile (encoder + H0 at K0, then cumulative steps), CUDA-synchronized, batch 1,
  full tile, fp32 as in the staff runner; peak allocated memory per tile at K = 8.
Per-image counts (metrics.Counts fields) for every K and set go to counts.npz, so paired image-bootstrap
intervals of the score or of K4-K1 can be computed later without a GPU.

On SCC, from project_a/cli:
  qsub -N ksweep .../diag/run_diag.sh ksweep.py --run fdzeolla-attempt11-k2b-t2-e80 --out weights/ksweep/T2-e80
  SPADE state ablation (C, Dec 9), K up to 4 only:
  ... ksweep.py --run RUN --weights refiner_ema --kmax 4 --interventions plain spade_frozen spade_off --out ...
Writes OUT/ksweep.json (+ counts.npz) and prints tables.
"""
import argparse
import contextlib
import json
import sys
import time
from dataclasses import astuple, fields
from pathlib import Path

import numpy as np

KMAX = 8
INTERVENTIONS = ("plain", "reset", "nofb")
SPADE_INTERVENTIONS = ("spade_frozen", "spade_off")


@contextlib.contextmanager
def image_override(model, name, y0, z0):
    """spade_frozen: the image CNN gets (y0, z0) at every step; spade_off: no SPADE conditioning. Else no-op."""
    if name not in SPADE_INTERVENTIONS:
        yield
        return
    cnn = model.image
    if cnn is None or getattr(cnn, "cond", None) != "spade":
        raise ValueError(f"{name} needs image.cond=spade")
    if name == "spade_off":
        cnn.cond = "none"                                  # forward() then skips the state: gamma = beta = 0
        try:
            yield
        finally:
            cnn.cond = "spade"
        return
    forward = cnn.forward
    cnn.forward = lambda image, logits=None, z=None: forward(image, y0, z0)
    try:
        yield
    finally:
        del cnn.forward                                    # back to the class method


def run_steps(model, features, y0, name, kmax, after_step=None):
    """[y_0 .. y_kmax] logits under one intervention (plain, reset, nofb, spade_frozen, spade_off)."""
    from submission.model import state_parts
    state = model.initialize(features, y0)
    ys, y = [y0], y0
    with image_override(model, name, y0, state_parts(state)[0]):
        for _ in range(kmax):
            if name == "reset":
                state = model.initialize(features, y0)
            state, y = model.step(features, state, y0 if name == "nofb" else y)
            if after_step is not None:
                after_step()
            ys.append(y)
    return ys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder under weights/")
    p.add_argument("--weights", default="refiner_best", help="weights stem in the run folder")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--stress-manifest", type=Path, default=Path("weights/eval/val_fold0_stress/manifest.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-images", type=int, help="smoke test: first N tiles of each set")
    p.add_argument("--device", default=None)
    p.add_argument("--kmax", type=int, default=KMAX)
    p.add_argument("--interventions", nargs="+", default=list(INTERVENTIONS),
                   choices=INTERVENTIONS + SPADE_INTERVENTIONS, help="plain is required (score)")
    args = p.parse_args()
    if "plain" not in args.interventions:
        p.error("--interventions must include plain")
    kmax, names = args.kmax, tuple(args.interventions)

    import torch
    sys.path.insert(0, ".")
    from common import load_manifest
    from data import load_image
    from evaluation import _labels
    from examples import load_model
    from metrics import Counts, image_counts, leaderboard_score, summarize
    from splits import DEFAULT_FOLDS, default_data_root, read_folds

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    folder = Path("weights") / args.run / f"fold{args.fold}"
    h0 = json.loads((folder / "run.json").read_text())["eval_h0"]
    model, base = load_model(folder / f"{args.weights}.safetensors", Path(h0), device)
    n_params = sum(q.numel() for q in model.parameters())
    sets = {"ordinary": [r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.fold],
            "stress": load_manifest(args.stress_manifest)}
    if args.max_images:
        sets = {k: v[:args.max_images] for k, v in sets.items()}
    print(f"{args.run}/{args.weights}: {n_params:,} refiner params, "
          + ", ".join(f"{len(v)} {k}" for k, v in sets.items()) + f" tiles, {device}", flush=True)

    def sync():
        if cuda:
            torch.cuda.synchronize()

    @torch.no_grad()
    def run(image):
        """{intervention: [y_0 .. y_KMAX] probabilities} and cumulative seconds to reach each y_K (plain)."""
        out, times = {}, []
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        sync()
        t0 = time.perf_counter()
        features, y0 = base(image)
        sync()
        times.append(time.perf_counter() - t0)
        for name in names:
            tick = (lambda: (sync(), times.append(time.perf_counter() - t0))) if name == "plain" else None
            ys = run_steps(model, features, y0, name, kmax, tick)
            out[name] = [torch.sigmoid(v.float())[0, 0].cpu().numpy() for v in ys]
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
        return out, times, peak

    keys = [f.name for f in fields(Counts)]
    result = {"run": args.run, "weights": args.weights, "eval_h0": h0, "refiner_params": n_params,
              "kmax": kmax, "interventions": list(names), "sets": {}}
    arrays = {}
    for set_name, rows in sets.items():
        groups = {}                                       # (intervention, group) -> [Counts per K]
        per_image = np.zeros((len(rows), len(names), kmax + 1, len(keys)), dtype=np.int64)
        all_times, peaks = [], []
        for i, r in enumerate(rows):
            labels = _labels(r)
            outs, times, peak = run(load_image(r["image"])[None].to(device))
            if i > 0:                                     # first tile includes CUDA warm-up
                all_times.append(times)
                peaks.append(peak)
            tags = ["all", r["domain"]]
            kind = r.get("corruption", {}).get("kind") if set_name == "stress" else None
            if kind:
                tags.append(kind)
            for a, name in enumerate(names):
                for k in range(kmax + 1):
                    c = image_counts(outs[name][k], labels)
                    per_image[i, a, k] = astuple(c)
                    for tag in tags:
                        groups.setdefault((name, tag), [Counts() for _ in range(kmax + 1)])[k] += c
            if (i + 1) % 200 == 0:
                print(f"  {set_name}: {i + 1}/{len(rows)}", flush=True)
        arrays[set_name] = per_image
        res = {}
        for (name, tag), cs in groups.items():
            res.setdefault(name, {})[tag] = [
                {m: 100 * summarize(c)[key] for m, key in (("quality", "quality"), ("iou", "road_iou"),
                                                         ("cldice", "cldice"), ("biou", "boundary_iou"))}
                for c in cs]
        t = np.asarray(all_times) if all_times else np.zeros((1, kmax + 1))
        res["latency_ms"] = {"mean": (1000 * t.mean(0)).tolist(), "median": (1000 * np.median(t, 0)).tolist()}
        res["peak_mem_gib_k8"] = max(peaks) if peaks else None      # at K = kmax
        result["sets"][set_name] = res

    o, s = result["sets"]["ordinary"]["plain"]["all"], result["sets"]["stress"]["plain"]["all"]
    result["score"] = leaderboard_score(*(o[k]["quality"] / 100 for k in (1, 2, 4)), s[4]["quality"] / 100)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ksweep.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(args.out / "counts.npz", fields=np.asarray(keys), interventions=np.asarray(names),
                        ordinary_ids=np.asarray([r["id"] for r in sets["ordinary"]]),
                        stress_ids=np.asarray([r["id"] for r in sets["stress"]]), **arrays)
    report(result)


def report(result):
    print(f"\n{result['run']}/{result['weights']}  score {result['score']:.2f}  params {result['refiner_params']:,}")
    for set_name, res in result["sets"].items():
        lat = res["latency_ms"]["median"]
        kmax = len(lat) - 1
        print(f"\n[{set_name}] quality by K (0..{kmax}); latency = median ms to reach y_K; "
              f"peak mem {res['peak_mem_gib_k8']} GiB")
        print(f"{'':16s}" + "".join(f"{f'K{k}':>8s}" for k in range(kmax + 1)))
        print(f"{'latency ms':16s}" + "".join(f"{v:8.1f}" for v in lat))
        for name in result.get("interventions", ("plain", "reset", "nofb")):
            for tag, per_k in sorted(res[name].items()):
                if name != "plain" and tag != "all":
                    continue
                print(f"{name + ' ' + tag:16s}" + "".join(f"{v['quality']:8.2f}" for v in per_k))
        for m in ("iou", "cldice", "biou"):
            print(f"{'plain all ' + m:16s}" + "".join(f"{v[m]:8.2f}" for v in res["plain"]["all"]))


if __name__ == "__main__":
    main()
