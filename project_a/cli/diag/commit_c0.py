"""C0: inference-only commitment ("freeze confident pixels") on a trained refiner, no training.

Idea (docs/experiments/DatedDevelopmentPlans/confidence_ordered_refinement.md): like masked diffusion LMs, pixels the loop is confident
about are committed and never change again; later steps only change the rest.

Variants, each unrolled to K=8 from the same y0 and features:
  free          the normal loop (reference)
  post1_tT      c_0 = 0 (step 1 may change any pixel); after each step t: c_t = c_{t-1} | |y_t| > T;
                step t+1 keeps y where c_t (y_t+1 = y_t there). The candidate for C1.
  y0_tT         same, but c_0 = |y0| > T: confident H0 pixels are frozen before step 1 (what C1 must avoid)
for T in --taus (default 2, 3, 4; logits, so |y| > 3 = p > 0.95 or < 0.05).

Reports, pooled over the fold, all / urban / rural:
  1. metrics (quality, IoU, clDice, BIoU) at K = 1, 2, 4, 8 per variant, plus the selection score
     (.2 K1 + .2 K2 + .4 K4 + .2 stress K4) when the stress set is given
  2. H0 calibration: share of H0's wrong pixels with |y0| > T (FP / FN): what y0_tT freezes wrong for good
  3. H0 errors under post1_tT, from the free run (K4 and K8):
       g1 fixed at step 1 (freezing never touches them)
       g2 wrong after step 1, |y1| <= T, fixed later       (still fixable when frozen)
       g3 wrong after step 1, |y1| >  T, fixed later       (blocked by freezing: the lost fixes)
       g4 never fixed
     and the exact effect: free right & frozen wrong (lost fixes) vs free wrong & frozen right (breaks avoided),
     all pixels, by region (edge band <= 3 px of a true road edge = the BIoU band, road interior, background)
  4. frozen errors per step (post1_tT): newly committed pixels that are wrong when committed (and so stay wrong),
     FP / FN, by region; FN on the true skeleton (a frozen gap: clDice); FP inside label holes <= 64 px
     (label noise, label_holes.py definition)
  5. 16-px patches per step (post1_tT): fully committed / mixed / none, for patches with and without true road
     (only fully committed patches could skip the core, C5)

Run from project_a/cli:
  python .../commit_c0.py --weights weights/RUN/fold0/refiner_best.safetensors --h0 H0 --out weights/RUN/fold0/commit_c0
  [--stress-manifest weights/eval/val_fold0_stress/manifest.json]  [--max-images N]  [--taus 2,3,4]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import binary_dilation, binary_erosion
from skimage.morphology import skeletonize

sys.path.insert(0, ".")
from common import load_manifest
from data import load_image
from evaluation import _labels, selection_score
from examples import load_model
from metrics import SQUARE, Counts, image_counts, summarize
from splits import DEFAULT_FOLDS, default_data_root, read_folds

MAXK = 8
KS = (1, 2, 4, 8)                      # metric checkpoints
REGIONS = ("edge", "road_in", "bg")
METRICS = (("quality", "quality"), ("iou", "road_iou"), ("cldice", "cldice"), ("biou", "boundary_iou"))
PATCH = 16
HOLE_MAX = 64


@torch.no_grad()
def unroll(model, features, y0, tau=None, from_y0=False):
    """Logits and commit masks for t = 0..MAXK. tau None = the free loop."""
    state, y = model.initialize(features, y0), y0
    c = (y0.abs() > tau) if (tau is not None and from_y0) else torch.zeros_like(y0, dtype=torch.bool)
    ys, cs = {0: y0}, {0: c}
    for t in range(1, MAXK + 1):
        state, y_new = model.step(features, state, y)
        if tau is not None:
            y_new = torch.where(c, y, y_new)            # committed pixels keep their value
            c = c | (y_new.abs() > tau)
        y = y_new
        ys[t], cs[t] = y, c
    to_np = lambda d: {k: v.float()[0, 0].cpu().numpy() if v.dtype != torch.bool else v[0, 0].cpu().numpy()
                       for k, v in d.items()}
    return to_np(ys), to_np(cs)


class Truth:
    """Per-image label parts reused across the many predictions scored on it."""

    def __init__(self, labels):
        self.labels = labels
        self.valid = labels != 0
        self.truth = labels == 3
        self.sg = skeletonize(self.truth, method="zhang")
        self.safe = binary_erosion(self.valid, structure=SQUARE, iterations=3, border_value=0)
        self.bg_band = self.boundary(self.truth)
        band = binary_dilation(self.truth, SQUARE, iterations=3) & ~binary_erosion(
            self.truth, SQUARE, iterations=3, border_value=0)
        band &= self.valid
        self.reg = {"edge": band, "road_in": self.truth & ~band & self.valid,
                    "bg": ~self.truth & ~band & self.valid}
        self.sk_true = self.sg & self.valid
        comp, _ = ndimage.label(~self.truth)                       # label_holes.py: enclosed non-road <= 64 px
        sizes = np.bincount(comp.ravel())
        border = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
        small = sizes <= HOLE_MAX
        small[0] = False
        small[border] = False
        self.holes = small[comp] & self.valid

    def boundary(self, mask):
        return mask & ~binary_erosion(mask, structure=SQUARE, iterations=3, border_value=0) & self.safe

    def counts(self, logit):
        """metrics.image_counts for logit >= 0 (p >= 0.5), with the truth parts cached."""
        predicted = (logit >= 0) & self.valid
        sp = skeletonize(predicted, method="zhang")
        bp = self.boundary(predicted)
        n = lambda x: int(np.count_nonzero(x))
        return Counts(n(self.valid), n(predicted & self.truth), n(predicted | self.truth), n(sp), n(self.sg),
                      n(sp & self.truth), n(self.sg & predicted), n(bp & self.bg_band), n(bp | self.bg_band))


def patch_shares(c, valid, truth):
    """(fully committed, mixed, none) counts of 16-px patches with valid pixels, split by true road in the patch."""
    H, W = c.shape
    h, w = H // PATCH, W // PATCH
    blk = lambda a: a[:h * PATCH, :w * PATCH].reshape(h, PATCH, w, PATCH).sum(axis=(1, 3))
    nv, nc, nr = blk(valid), blk(c & valid), blk(truth & valid)
    has = nv > 0
    out = {}
    for name, sel in (("road", has & (nr > 0)), ("noroad", has & (nr == 0))):
        out[f"{name}_full"] = int((sel & (nc == nv)).sum())
        out[f"{name}_none"] = int((sel & (nc == 0)).sum())
        out[f"{name}_mixed"] = int((sel & (nc > 0) & (nc < nv)).sum())
    return out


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
    p.add_argument("--taus", default="2,3,4")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    taus = [float(t) for t in args.taus.split(",")]
    variants = [("free", None, False)] + [(f"post1_t{t:g}", t, False) for t in taus] \
        + [(f"y0_t{t:g}", t, True) for t in taus]
    device = torch.device(args.device)
    model, base = load_model(args.weights, args.h0, device)
    args.out.mkdir(parents=True, exist_ok=True)

    res = {"weights": str(args.weights), "taus": taus, "sets": {}}
    checked = False
    for set_name, rows in rows_for(args):
        counts = defaultdict(Counts)            # (dom, variant, K)
        acc = defaultdict(float)                # (dom, key)
        for i, r in enumerate(rows):
            image, labels = load_image(r["image"])[None].to(device), _labels(r)
            features, y0 = base(image)
            T = Truth(labels)
            doms = ("all", r["domain"])
            for dom in doms:
                acc[(dom, "images")] += 1
                acc[(dom, "valid")] += T.valid.sum()
                acc[(dom, "sk_true")] += T.sk_true.sum()
            runs = {}
            for name, tau, from_y0 in variants:
                ys, cs = unroll(model, features, y0, tau, from_y0)
                runs[name] = (ys, cs)
                for k in KS:
                    c = T.counts(ys[k])
                    if not checked and name == "free" and k == 1:       # cached counts == metrics.image_counts
                        ref = image_counts((1 / (1 + np.exp(-ys[k].astype(np.float64)))).astype(np.float32), labels)
                        if c != ref:   # can differ only on pixels with |logit| ~ 1e-7 (float32 sigmoid)
                            print(f"warning: cached counts {c} != image_counts {ref}", flush=True)
                        checked = True
                    for dom in doms:
                        counts[(dom, name, k)] += c

            free = runs["free"][0]
            right = {k: ((free[k] >= 0) == T.truth) & T.valid for k in free}
            err0 = ~right[0] & T.valid
            fp0, fn0 = err0 & ~T.truth, err0 & T.truth
            vals = {"err0": err0.sum(), "err0_fp": fp0.sum(), "err0_fn": fn0.sum()}
            for tau in taus:
                tg = f"t{tau:g}"
                conf0 = np.abs(free[0]) > tau
                vals[f"{tg}:h0conf_fp"] = (fp0 & conf0).sum()
                vals[f"{tg}:h0conf_fn"] = (fn0 & conf0).sum()
                conf1 = np.abs(free[1]) > tau
                for kk in (4, 8):
                    late = err0 & ~right[1] & right[kk]
                    vals[f"{tg}:K{kk}:g1"] = (err0 & right[1]).sum()
                    vals[f"{tg}:K{kk}:g2"] = (late & ~conf1).sum()
                    vals[f"{tg}:K{kk}:g3"] = (late & conf1).sum()
                    vals[f"{tg}:K{kk}:g4"] = (err0 & ~right[1] & ~right[kk]).sum()
                    fr = runs[f"post1_{tg}"][0][kk]
                    fright = ((fr >= 0) == T.truth) & T.valid
                    lost, avoided = right[kk] & ~fright, ~right[kk] & fright
                    for reg in REGIONS:
                        vals[f"{tg}:K{kk}:lost_{reg}"] = (lost & T.reg[reg]).sum()
                        vals[f"{tg}:K{kk}:avoided_{reg}"] = (avoided & T.reg[reg]).sum()
                    vals[f"{tg}:K{kk}:lost_h0err"] = (lost & err0).sum()
                ys, cs = runs[f"post1_{tg}"]
                for t in range(1, MAXK + 1):
                    new = cs[t] & ~cs[t - 1] & T.valid
                    wrong = new & ((ys[t] >= 0) != T.truth)
                    vals[f"{tg}:s{t}:new"] = new.sum()
                    vals[f"{tg}:s{t}:committed"] = (cs[t] & T.valid).sum()
                    vals[f"{tg}:s{t}:wrong_fp"] = (wrong & ~T.truth).sum()
                    vals[f"{tg}:s{t}:wrong_fn"] = (wrong & T.truth).sum()
                    for reg in REGIONS:
                        vals[f"{tg}:s{t}:wrong_{reg}"] = (wrong & T.reg[reg]).sum()
                    vals[f"{tg}:s{t}:fn_on_skel"] = (wrong & T.truth & T.sk_true).sum()
                    vals[f"{tg}:s{t}:fp_in_hole"] = (wrong & ~T.truth & T.holes).sum()
                    vals[f"{tg}:s{t}:h0err_frozen"] = (wrong & err0).sum()
                    for key, v in patch_shares(cs[t], T.valid, T.truth).items():
                        vals[f"{tg}:s{t}:p_{key}"] = v
            for dom in doms:
                for key, v in vals.items():
                    acc[(dom, key)] += float(v)
            if (i + 1) % 50 == 0 or i + 1 == len(rows):
                print(f"{set_name}: {i + 1}/{len(rows)} images", flush=True)

        out = {}
        for dom in ("all", "urban", "rural"):
            if acc[(dom, "valid")] == 0:
                continue
            g = lambda key: acc[(dom, key)]
            nv = g("valid")
            d = {"images": int(g("images")),
                 "metrics": {name: {f"K{k}": {m: round(100 * summarize(counts[(dom, name, k)])[key], 3)
                                              for m, key in METRICS} for k in KS} for name, _, _ in variants},
                 "h0_errors_ppm": {"all": round(1e6 * g("err0") / nv, 1), "fp": round(1e6 * g("err0_fp") / nv, 1),
                                   "fn": round(1e6 * g("err0_fn") / nv, 1)},
                 "tau": {}}
            e0 = max(g("err0"), 1)
            for tau in taus:
                tg = f"t{tau:g}"
                t = {"h0_confident_err_pct": {"fp": round(100 * g(f"{tg}:h0conf_fp") / max(g("err0_fp"), 1), 2),
                                              "fn": round(100 * g(f"{tg}:h0conf_fn") / max(g("err0_fn"), 1), 2)},
                     "groups_pct_of_h0_err": {}, "lost_vs_avoided_ppm": {}, "steps": {}}
                for kk in (4, 8):
                    t["groups_pct_of_h0_err"][f"K{kk}"] = {gg: round(100 * g(f"{tg}:K{kk}:{gg}") / e0, 2)
                                                          for gg in ("g1", "g2", "g3", "g4")}
                    la = {f"{w}_{reg}": round(1e6 * g(f"{tg}:K{kk}:{w}_{reg}") / nv, 1)
                          for w in ("lost", "avoided") for reg in REGIONS}
                    la["lost"] = round(sum(la[f"lost_{r}"] for r in REGIONS), 1)
                    la["avoided"] = round(sum(la[f"avoided_{r}"] for r in REGIONS), 1)
                    la["lost_h0err"] = round(1e6 * g(f"{tg}:K{kk}:lost_h0err") / nv, 1)
                    t["lost_vs_avoided_ppm"][f"K{kk}"] = la
                for s in range(1, MAXK + 1):
                    new = max(g(f"{tg}:s{s}:new"), 1)
                    wfp, wfn = g(f"{tg}:s{s}:wrong_fp"), g(f"{tg}:s{s}:wrong_fn")
                    st = {"committed_pct": round(100 * g(f"{tg}:s{s}:committed") / nv, 2),
                          "new_pct": round(100 * g(f"{tg}:s{s}:new") / nv, 3),
                          "new_wrong_pct": round(100 * (wfp + wfn) / new, 3),
                          "wrong_fp_ppm": round(1e6 * wfp / nv, 1), "wrong_fn_ppm": round(1e6 * wfn / nv, 1),
                          "fn_on_skel_pct_of_skel": round(100 * g(f"{tg}:s{s}:fn_on_skel") / max(g("sk_true"), 1), 3),
                          "fp_in_label_hole_ppm": round(1e6 * g(f"{tg}:s{s}:fp_in_hole") / nv, 1),
                          "h0err_frozen_pct_of_h0_err": round(100 * g(f"{tg}:s{s}:h0err_frozen") / e0, 3)}
                    for reg in REGIONS:
                        st[f"wrong_{reg}_ppm"] = round(1e6 * g(f"{tg}:s{s}:wrong_{reg}") / nv, 1)
                    for kind in ("road", "noroad"):
                        tot = max(sum(g(f"{tg}:s{s}:p_{kind}_{x}") for x in ("full", "mixed", "none")), 1)
                        st[f"patches_{kind}_pct"] = {x: round(100 * g(f"{tg}:s{s}:p_{kind}_{x}") / tot, 1)
                                                     for x in ("full", "mixed", "none")}
                    t["steps"][f"s{s}"] = st
                d["tau"][tg] = t
            out[dom] = d
        res["sets"][set_name] = out

    if "stress" in res["sets"]:                    # leaderboard-style score per variant (fold 0)
        res["score"] = {}
        for name, _, _ in variants:
            o = {k: {"quality": res["sets"]["ordinary"]["all"]["metrics"][name][f"K{k}"]["quality"] / 100}
                 for k in (1, 2, 4)}
            s = {4: {"quality": res["sets"]["stress"]["all"]["metrics"][name]["K4"]["quality"] / 100}}
            res["score"][name] = round(100 * selection_score(o, s), 3)

    (args.out / "commit_c0.json").write_text(json.dumps(res, indent=1))
    print(f"\n{args.weights}")
    if "score" in res:
        print("score: " + "  ".join(f"{n} {v:.2f}" for n, v in res["score"].items()))
    for set_name, out in res["sets"].items():
        for dom, d in out.items():
            print(f"\n[{set_name} / {dom}] {d['images']} images   H0 errors {d['h0_errors_ppm']}")
            for name, mk in d["metrics"].items():
                print(f"  {name:10s} " + " | ".join(f"{k} Q {v['quality']:.2f} cl {v['cldice']:.2f} B {v['biou']:.2f}"
                                                    for k, v in mk.items()))
            for tg, t in d["tau"].items():
                print(f"  -- {tg}: H0 confident errors FP/FN % {t['h0_confident_err_pct']}")
                for kk, gr in t["groups_pct_of_h0_err"].items():
                    la = t["lost_vs_avoided_ppm"][kk]
                    print(f"     {kk} groups % of H0 err {gr}   lost {la['lost']} (H0-err {la['lost_h0err']}) "
                          f"vs avoided {la['avoided']} ppm")
                print("     step committed%  new%   new-wrong%  FP/FN ppm   edge/in/bg ppm   FN-skel%  FP-hole ppm  "
                      "road patches full/mixed/none %")
                for s, st in t["steps"].items():
                    rp = st["patches_road_pct"]
                    print(f"     {s:4s} {st['committed_pct']:8.2f} {st['new_pct']:6.3f} {st['new_wrong_pct']:8.3f}  "
                          f"{st['wrong_fp_ppm']:5.0f}/{st['wrong_fn_ppm']:<5.0f} {st['wrong_edge_ppm']:5.0f}/"
                          f"{st['wrong_road_in_ppm']:4.0f}/{st['wrong_bg_ppm']:<4.0f} "
                          f"{st['fn_on_skel_pct_of_skel']:7.3f} {st['fp_in_label_hole_ppm']:9.1f}   "
                          f"{rp['full']}/{rp['mixed']}/{rp['none']}")


if __name__ == "__main__":
    main()
