"""Image panels for the SPADE state ablation (docs/experiments/outstanding_diagnostics.md §J): is the U-Net in the loop?

For each tile, the same frozen weights run three ways (diag/ksweep.py interventions):
  plain         the U-Net gets the current loop state (p_t, 4p_t(1-p_t), z_t) at every step
  spade_frozen  the U-Net always gets the step-1 state (y0, z0): its output E stays at the step-1 value
  spade_off     SPADE conditioning removed (gamma = beta = 0)
Panel (4 columns): header row = image | truth | K=0 (H0) errors | H0 road probability
                   one row per mode = K=1 | K=2 | K=4 errors | K=4 road probability
                   last row = |E_2 - E_1| | |E_4 - E_1| (plain: how much the U-Net output changes with the state;
                              zero under spade_frozen by construction) | |p4 plain - p4 frozen| | |p4 plain - p4 off|
Error colors as in examples.py: white hit, red false road, blue missed, black background, gray no-data.

On SCC, from project_a/cli (GPU, a few minutes):
  qsub DIAG/run_diag.sh spade_panels.py --run RUN --weights refiner_ema --ids rural/302,rural/418 --out weights/X
Writes OUT/NN_<id>.jpg, OUT/scores.csv and OUT/README.md (small: copy the folder into docs/experiments as is).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

MODES = ("plain", "spade_frozen", "spade_off")
LABELS = {"plain": "plain", "spade_frozen": "state frozen at step 1", "spade_off": "SPADE off"}
KS = (1, 2, 4)


def run_modes(model, features, y0, kmax=4):
    """({mode: [y_0 .. y_kmax] logits}, [E_1 .. E_kmax] of the plain run)."""
    from ksweep import run_steps
    edges = []
    hook = model.image.register_forward_hook(lambda m, i, o: edges.append(o.detach()))
    try:
        out = {"plain": run_steps(model, features, y0, "plain", kmax)}
    finally:
        hook.remove()
    for name in MODES[1:]:
        out[name] = run_steps(model, features, y0, name, kmax)
    return out, edges


def edge_change(edges, t):
    """|E_t - E_1| averaged over channels, [H, W], and its mean relative to mean |E_1| (percent)."""
    d = (edges[t - 1] - edges[0]).abs().mean(1)[0].float().cpu()
    return d, 100 * float(d.mean() / edges[0].abs().mean().clamp_min(1e-12))


def change_tile(d, scale):
    from examples import _tile, colormap
    return _tile(colormap((d / max(scale, 1e-12)).clamp(0, 1).numpy() ** 0.5))   # sqrt: small changes visible


def quality(logits, labels):
    from metrics import image_counts, summarize
    return 100 * summarize(image_counts(logits.sigmoid().numpy(), labels))["quality"]


def panel(tile_id, image, labels, outs, edges):
    """One PIL panel; returns (panel, scores dict)."""
    from PIL import Image, ImageDraw
    from examples import TILE, _tile, diff_tile, error_tile, image_rgb, prob_tile, truth_tile
    y = {m: [v.float()[0, 0].cpu() for v in ys] for m, ys in outs.items()}
    q = {m: {k: quality(y[m][k], labels) for k in (0,) + KS} for m in MODES}
    (d2, r2), (d4, r4) = edge_change(edges, 2), edge_change(edges, 4)
    scale = float(max(np.quantile(d2.numpy(), 0.995), np.quantile(d4.numpy(), 0.995)))
    tiles = [(_tile(image_rgb(image)), "image"), (truth_tile(labels), "truth"),
             (error_tile(y["plain"][0], labels), f"K=0 (H0)  q {q['plain'][0]:.1f}"),
             (prob_tile(y["plain"][0], labels), "road probability, K=0")]
    for m in MODES:
        tiles += [(error_tile(y[m][k], labels), f"{LABELS[m]}: K={k}  q {q[m][k]:.1f}") for k in KS]
        tiles.append((prob_tile(y[m][4], labels), f"{LABELS[m]}: road probability, K=4"))
    tiles += [(change_tile(d2, scale), f"plain: U-Net change |E2 - E1|  ({r2:.1f}% of |E1|)"),
              (change_tile(d4, scale), f"plain: U-Net change |E4 - E1|  ({r4:.1f}% of |E1|)"),
              (diff_tile(y["plain"][4], y["spade_frozen"][4]), "|p4 plain - p4 state frozen|"),
              (diff_tile(y["plain"][4], y["spade_off"][4]), "|p4 plain - p4 SPADE off|")]
    cols, head, cap = 4, 34, 22
    rows = len(tiles) // cols
    out = Image.new("RGB", (cols * TILE, head + rows * (TILE + cap)), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8), f"{tile_id}   K=4 quality: plain {q['plain'][4]:.1f} / state frozen {q['spade_frozen'][4]:.1f}"
                      f" / SPADE off {q['spade_off'][4]:.1f}   white hit / red false road / blue missed / gray no-data",
              fill=(0, 0, 0))
    for i, (tile, caption) in enumerate(tiles):
        x, yy = (i % cols) * TILE, head + (i // cols) * (TILE + cap)
        draw.text((x + 6, yy + 4), caption, fill=(0, 0, 0))
        out.paste(tile, (x, yy + cap))
    row = {"id": tile_id, **{f"q_{m}_k{k}": round(q[m][k], 2) for m in MODES for k in (0,) + KS},
           "e_change_k2_pct": round(r2, 2), "e_change_k4_pct": round(r4, 2)}
    return out, row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder under weights/ (image.cond=spade)")
    p.add_argument("--weights", default="refiner_ema")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--ids", required=True, help="comma-separated tile ids, drawn in this order")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import json
    import torch
    sys.path.insert(0, ".")
    from data import load_image
    from evaluation import _labels
    from examples import SHARE_QUALITY, load_model
    from splits import DEFAULT_FOLDS, default_data_root, read_folds

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    folder = Path("weights") / args.run / f"fold{args.fold}"
    h0 = json.loads((folder / "run.json").read_text())["eval_h0"]
    model, base = load_model(folder / f"{args.weights}.safetensors", Path(h0), device)
    rows = {r["id"]: r for r in read_folds(DEFAULT_FOLDS, default_data_root()) if r["fold"] == args.fold}
    ids = [i.strip() for i in args.ids.split(",") if i.strip()]
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"not in fold {args.fold}: {missing}")
    args.out.mkdir(parents=True, exist_ok=True)
    scores = []
    for n, tile_id in enumerate(ids, 1):
        r = rows[tile_id]
        image = load_image(r["image"])[None].to(device)
        with torch.no_grad():
            features, y0 = base(image)
            outs, edges = run_modes(model, features, y0)
        im, row = panel(tile_id, image, _labels(r), outs, edges)
        name = f"{n:02d}_{tile_id.replace('/', '_')}.jpg"
        im.save(args.out / name, quality=SHARE_QUALITY)
        scores.append({**row, "file": name})
        print(f"{tile_id}: K4 plain {row['q_plain_k4']:.1f} frozen {row['q_spade_frozen_k4']:.1f} "
              f"off {row['q_spade_off_k4']:.1f}  |E4-E1| {row['e_change_k4_pct']:.1f}%", flush=True)
    with open(args.out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    lines = [f"# {args.title or 'SPADE state ablation panels'}", "",
             f"Made by `project_a/cli/diag/spade_panels.py` from `{args.run}/{args.weights}` (fold {args.fold}). "
             "Same frozen weights, three ways: plain (the U-Net sees the current loop state), state frozen at step 1 "
             "(U-Net output fixed at its step-1 value), SPADE off (no conditioning). Inference-time ablation: it shows "
             "the trained model relies on the state, not that training without it would be worse.", "",
             "Rows: H0 | plain | state frozen | SPADE off (K=1, K=2, K=4 errors and K=4 probability) | last row: how "
             "much the U-Net output E changes from step 1 (plain), and where the K=4 probability differs from plain. "
             "Colors: white hit, red false road, blue missed, gray no-data.", "",
             "| Tile | H0 | Plain K1 → K4 | State frozen K4 | SPADE off K4 | U-Net change K4 (% of E1) |",
             "|---|---|---|---|---|---|"]
    for s in scores:
        lines.append(f"| [{s['id']}]({s['file']}) | {s['q_plain_k0']:.1f} | {s['q_plain_k1']:.1f} → "
                     f"{s['q_plain_k4']:.1f} | {s['q_spade_frozen_k4']:.1f} | {s['q_spade_off_k4']:.1f} | "
                     f"{s['e_change_k4_pct']:.1f} |")
    lines.append("")
    for s in scores:
        lines += [f"## {s['id']}", "", f"![{s['id']}]({s['file']})", ""]
    (args.out / "README.md").write_text("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
