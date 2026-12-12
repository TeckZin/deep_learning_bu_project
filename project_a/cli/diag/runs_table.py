"""Summarize runs/<run>/fold<k>/history.csv for the architecture timeline table.

Read-only, stdlib only. Run from the team runs/ folder:
    python3 runs_table.py [fold] > runs_table.tsv

Per run: last epoch, best epoch by score proxy (.2K1 + .2K2 + .4K4 + .2 stress K4;
falls back to K4 when stress is missing), K0/K1/K2/K4 quality, K4 IoU/clDice/BIoU,
stress K4, EMA score at the best epoch (if logged), and training-state signals:
K4 change over the last 10 validated epochs, the epoch of minimum val loss K4,
and train loss over the last 10 epochs.
"""
import csv
import glob
import os
import sys

FOLD = sys.argv[1] if len(sys.argv) > 1 else "0"


def f(row, key):
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def score(row, prefix="val_"):
    k1, k2, k4 = (f(row, f"{prefix}quality_k{k}") for k in (1, 2, 4))
    st = f(row, f"{prefix}stress_quality_k4")
    if None in (k1, k2, k4):
        return None
    if st is None:
        return k4
    return 0.2 * k1 + 0.2 * k2 + 0.4 * k4 + 0.2 * st


def fmt(x, n=2):
    return "" if x is None else f"{x:.{n}f}"


cols = ["run", "last_ep", "best_ep", "score", "ema_score", "k0", "k1", "k2", "k4",
        "iou4", "cld4", "biou4", "stress4", "k4_last10", "minvl_ep", "trainloss_last10",
        "k8", "diag_k4"]
print("\t".join(cols))
for path in sorted(glob.glob(f"*/fold{FOLD}/history.csv")):
    run = path.split("/")[0]
    if "crashed" in run:
        continue
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        continue
    last = rows[-1]
    val = [r for r in rows if f(r, "val_quality_k4") is not None]
    if not val:
        print("\t".join([run, last.get("epoch", "")] + [""] * (len(cols) - 2)))
        continue
    best = max(val, key=lambda r: score(r) or -1)
    ep = lambda r: int(float(r["epoch"]))
    # K4 change over the last 10 epochs of validation
    lastv = val[-1]
    prev = [r for r in val if ep(r) <= ep(lastv) - 10]
    k4d = (f(lastv, "val_quality_k4") - f(prev[-1], "val_quality_k4")) if prev else None
    vl = [r for r in val if f(r, "val_loss_k4") is not None]
    minvl = ep(min(vl, key=lambda r: f(r, "val_loss_k4"))) if vl else None
    tl_now = f(last, "train_loss")
    tl_prev = [r for r in rows if ep(r) <= ep(last) - 10]
    tl_then = f(tl_prev[-1], "train_loss") if tl_prev else None       # None before epoch 11 (epoch 0 has no train loss)
    tld = (tl_now - tl_then) if tl_now is not None and tl_then is not None else None
    out = [run, str(ep(last)), str(ep(best)), fmt(score(best)), fmt(score(best, "val_ema_")),
           fmt(f(best, "val_quality_k0")), fmt(f(best, "val_quality_k1")),
           fmt(f(best, "val_quality_k2")), fmt(f(best, "val_quality_k4")),
           fmt(f(best, "val_iou_k4")), fmt(f(best, "val_cldice_k4")), fmt(f(best, "val_biou_k4")),
           fmt(f(best, "val_stress_quality_k4")), fmt(k4d), "" if minvl is None else str(minvl),
           fmt(tld, 4), fmt(f(best, "diag_quality_k8")), fmt(f(best, "diag_quality_k4"))]
    print("\t".join(out))
