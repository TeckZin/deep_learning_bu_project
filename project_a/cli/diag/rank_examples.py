"""C2 (docs/experiments/outstanding_diagnostics.md): pick example tiles for the slides from ksweep counts, no GPU.

Per-tile quality (0.5 IoU + 0.3 clDice + 0.2 BIoU, from metrics.summarize) on the ordinary fold tiles, plain
loop vs interventions, averaged over the given seeds (one ksweep counts.npz per seed). Rankings:
  z_helps   plain K4 - reset K4   (state z carried across steps vs re-initialized every step)
  k_gain    plain K4 - plain K1   (improvement from iterating)
  z_hurts / k_loss  the same deltas, most negative first (failures, TA: show both)
A tile enters a "helps"/"gain" list only if the delta has the same sign on every seed. Tiles with less than
--min-road road (road_frac from a reeval scores.csv, same rule as examples.py) are skipped: near-empty tiles
score 1.0 and swing on a few pixels.

Writes OUT/rankings.csv (all tiles, all deltas), OUT/ids_<ranking>.txt (top --n, one id per line, for
examples.py --ids FILE) and OUT/ids_cross_model.txt (top --pick of each ranking, de-duplicated).

From project_a/cli:
  python diag/rank_examples.py --counts weights/ksweep/imglr3-e80-ema/counts.npz \
      weights/ksweep/imglr3-e80-s1-ema/counts.npz --road weights/reeval_s0/imglr3-e80-ema/scores.csv \
      --check weights/reeval_s0/imglr3-e80-ema/scores.csv --out weights/c2_rankings
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import Counts, summarize  # noqa: E402

RANKINGS = {  # name: (intervention a, K a, intervention b, K b, sign); delta = a - b, sorted by sign * delta
    "z_helps": ("plain", 4, "reset", 4, 1),
    "k_gain": ("plain", 4, "plain", 1, 1),
    "z_hurts": ("plain", 4, "reset", 4, -1),
    "k_loss": ("plain", 4, "plain", 1, -1),
}


def quality(counts_npz):
    """ids, {intervention: (tiles, K+1) per-tile quality in percent} on the ordinary set."""
    d = np.load(counts_npz)
    fields = [str(f) for f in d["fields"]]
    if fields != list(Counts.__dataclass_fields__):
        raise ValueError(f"{counts_npz}: unexpected fields {fields}")
    arr = d["ordinary"]                                   # (tiles, interventions, K+1, fields)
    q = np.zeros(arr.shape[:3])
    for i, j, k in np.ndindex(*q.shape):
        q[i, j, k] = 100 * summarize(Counts(*map(int, arr[i, j, k])))["quality"]
    return [str(x) for x in d["ordinary_ids"]], {str(n): q[:, j] for j, n in enumerate(d["interventions"])}


def read_scores(path):
    with open(path) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--counts", type=Path, nargs="+", required=True, help="ksweep counts.npz, one per seed")
    p.add_argument("--road", type=Path, required=True, help="reeval/examples scores.csv with road_frac per id")
    p.add_argument("--check", type=Path, nargs="*", default=[],
                   help="scores.csv of the same checkpoint(s), in --counts order: per-tile q_k1/q_k4 must match")
    p.add_argument("--min-road", type=float, default=0.01)
    p.add_argument("--n", type=int, default=10, help="ids per ranking file")
    p.add_argument("--pick", type=int, default=3, help="top ids per ranking in ids_cross_model.txt")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    seeds = [quality(c) for c in args.counts]
    ids = seeds[0][0]
    if any(s[0] != ids for s in seeds):
        raise ValueError("counts files cover different tiles")
    for path, (_, q) in zip(args.check, seeds):
        ref = read_scores(path)
        for k in (1, 4):
            err = max(abs(q["plain"][i, k] - float(ref[t][f"q_k{k}"])) for i, t in enumerate(ids))
            print(f"check {path}: max |q_k{k} ksweep - reeval| = {err:.2e}")
            if err > 0.5:                                 # GPU noise at the 0.5 threshold is ~0.1 point
                raise ValueError("ksweep and reeval per-tile quality disagree")
    road = {t: float(r["road_frac"]) for t, r in read_scores(args.road).items()}
    keep = np.array([road[t] >= args.min_road for t in ids])

    deltas = {}                                           # name -> (seeds, tiles)
    for name, (a, ka, b, kb, _) in RANKINGS.items():
        deltas[name] = np.stack([q[a][:, ka] - q[b][:, kb] for _, q in seeds])

    rows = []
    for i, t in enumerate(ids):
        row = {"id": t, "road_frac": f"{road[t]:.4f}", "kept": int(keep[i])}
        for s, (_, q) in enumerate(seeds):
            row |= {f"s{s}_q_k1": f"{q['plain'][i, 1]:.2f}", f"s{s}_q_k4": f"{q['plain'][i, 4]:.2f}",
                    f"s{s}_reset_k4": f"{q['reset'][i, 4]:.2f}"}
        for name in ("z_helps", "k_gain"):
            for s in range(len(seeds)):
                row[f"s{s}_{name}"] = f"{deltas[name][s, i]:.2f}"
            row[f"mean_{name}"] = f"{deltas[name][:, i].mean():.2f}"
        rows.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "rankings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    picked = []
    header = "".join(f"  s{s}" + " " * 4 for s in range(len(seeds)))
    for name, (*_, sign) in RANKINGS.items():
        d = sign * deltas[name]                           # positive = belongs in this list
        ok = keep & (d > 0).all(0)
        order = [i for i in np.argsort(-d.mean(0), kind="stable") if ok[i]][: args.n]
        (args.out / f"ids_{name}.txt").write_text(
            f"# C2 {name} ({' '.join(map(str, RANKINGS[name][:4]))}), from {', '.join(map(str, args.counts))}\n"
            + "".join(f"{ids[i]}\n" for i in order))
        print(f"\n{name}: {ok.sum()} eligible tiles (same sign on all seeds, road >= {args.min_road})")
        print(f"  {'id':<12} {'mean':>6}{header} road   K1 s0  K4 s0")
        for i in order:
            per = "".join(f"{deltas[name][s, i]:+8.2f}" for s in range(len(seeds)))
            print(f"  {ids[i]:<12} {deltas[name][:, i].mean():+6.2f}{per}  {road[ids[i]]:.3f}"
                  f"  {seeds[0][1]['plain'][i, 1]:5.1f}  {seeds[0][1]['plain'][i, 4]:5.1f}")
        picked += [ids[i] for i in order[: args.pick] if ids[i] not in picked]
    (args.out / "ids_cross_model.txt").write_text(
        "# C2 top picks per ranking (z_helps, k_gain, z_hurts, k_loss), for examples.py --ids\n"
        + "".join(f"{t}\n" for t in picked))
    print(f"\ncross-model ids ({len(picked)}): {','.join(picked)}\nwrote {args.out}")


if __name__ == "__main__":
    main()
