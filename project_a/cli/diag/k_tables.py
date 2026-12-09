"""Quality / IoU / clDice / BIoU by refinement step K, normal and stress, as markdown tables.

Read-only, stdlib only. Run from the team runs/ folder:
    python3 ../code/fdzeolla/diag/k_tables.py > k_tables.md

Compact summary: one row per model (score, quality by K, stress, K4 metrics normal + stress from the ksweeps).
Summary: leaderboard layout, completed seeds only, mean over seeds (EMA validation).
Part 1 (history.csv, last validated epoch, EMA weights): K0 (H0, same for raw and EMA), K1, K2, K4 per metric,
and stress K4 (training only logs stress quality at K4).
Part 2 (ksweep/<name>/ksweep.json): K0..K8 on all fold-0 tiles and the stress copy, per metric, plus the
reset / no-feedback interventions at K4 and the stress families.
"""
import csv
import json
import os

RUNS = [  # (label, run folder) in slide order
    ("ViT-L s0", "fdzeolla-attempt11-k2b-t2-vitl-e80"),
    ("ViT-L s1", "fdzeolla-attempt11-k2b-t2-vitl-e80-s1"),
    ("ViT-L + imglr3 s0", "fdzeolla-attempt11-k2b-t2-vitl-imglr3-e80"),
    ("ViT-L + imglr3 s1", "fdzeolla-attempt11-k2b-t2-vitl-imglr3-e80-s1"),
    ("T2 s0", "fdzeolla-attempt11-k2b-t2-e80"),
    ("T2 s1", "fdzeolla-attempt11-k2b-t2-e80-s1"),
    ("imglr3 s0", "fdzeolla-attempt11-k2b-t2-imglr3-e80"),
    ("imglr3 s1", "fdzeolla-attempt11-k2b-t2-imglr3-e80-s1"),
    ("SPADE + T2 + imglr3 (C) s0", "fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80"),
    ("SPADE + T2 + imglr3 (C) s1", "fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80-s1"),
    ("unetmid s0", "fdzeolla-attempt11-k2b-unetmid-e80"),
    ("unetmid s1", "fdzeolla-attempt11-k2b-unetmid-e80-s1"),
    ("U-Net SPADE s0", "fdzeolla-attempt11-k2b-unetmid-spade-e80"),
    ("U-Net SPADE s1", "fdzeolla-attempt11-k2b-unetmid-spade-e80-s1"),
    ("SPADE + imglr3 (A) s0", "samc-attempt11-k2b-unetmid-spade-imglr3-e80"),
    ("SPADE + imglr3 (A) s1", "samc-attempt11-k2b-unetmid-spade-imglr3-e80-s1"),
    ("SPADE + T2 (B) s0", "tant1-attempt11-k2b-t2-unetmid-spade-e80"),
    ("SPADE + T2 (B) s1", "tant1-attempt11-k2b-t2-unetmid-spade-e80-s1"),
    ("K2b-e80 s0", "fdzeolla-attempt11-k2b-e80"),
    ("K2b-e80 s1", "fdzeolla-attempt11-k2b-e80-s1"),
    ("one-step", "fdzeolla-attempt11-k2b-onestep-e80"),
]
KSWEEPS = [  # (label, ksweep folder)
    ("T2 s0 EMA", "T2-e80-ema"),
    ("T2 s1 EMA", "T2-e80-s1-ema"),
    ("imglr3 s0 EMA", "imglr3-e80-ema"),
    ("imglr3 s1 EMA", "imglr3-e80-s1-ema"),
    ("C s0 EMA", "spade-t2lr3-ema"),
    ("C s1 EMA", "spade-t2lr3-s1-ema"),
    ("one-step EMA", "onestep-e80-ema"),
    ("ViT-L s0 EMA", "vitl-e80-ema"),
    ("ViT-L s1 EMA", "vitl-e80-s1-ema"),
    ("U-Net SPADE s0 EMA", "spade-e80-ema"),
    ("U-Net SPADE s1 EMA", "spade-e80-s1-ema"),
    ("A s0 EMA", "spade-lr3-ema"),
    ("A s1 EMA", "spade-lr3-s1-ema"),
    ("B s0 EMA", "spade-t2-ema"),
    ("B s1 EMA", "spade-t2-s1-ema"),
]
SPADE_ABL = [  # (label, ksweep folder from ksweep.py --interventions plain spade_frozen spade_off --kmax 4)
    ("C s0 EMA", "spade-t2lr3-ema-spadeabl"),
    ("C s1 EMA", "spade-t2lr3-s1-ema-spadeabl"),
]
METRICS = [("quality", "Quality"), ("iou", "IoU"), ("cldice", "clDice"), ("biou", "BIoU")]
FINAL_EPOCH = 80


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def fmt(x, sign=False):
    if x is None:
        return "–"
    return f"{x:+.2f}" if sign else f"{x:.2f}"


def last_ema_row(run, fold="0"):
    path = os.path.join(run, f"fold{fold}", "history.csv")
    if not os.path.exists(path):
        return None
    rows = [r for r in csv.DictReader(open(path)) if r.get("val_ema_quality_k4")]
    return rows[-1] if rows else None


def part1():
    rows = [(label, last_ema_row(run)) for label, run in RUNS]
    rows = [(label, r) for label, r in rows if r is not None]
    out = ["## 1. Per run: final EMA weights, all fold-0 tiles (history.csv)", "",
           "Epoch = last validated epoch; runs below epoch %d are still training (marked *)." % FINAL_EPOCH,
           "K0 is H0 (same for raw and EMA): ViT-S 55.64, ViT-L 58.09.", ""]

    def ep(r):
        e = int(r["epoch"])
        return f"{e}" + ("*" if e < FINAL_EPOCH else "")

    for key, name in METRICS:
        out += [f"### {name} by K", "",
                "| Run | Epoch | K0 | K1 | K2 | K4 | K4−K1 | K4−K0 |", "|---|---|---|---|---|---|---|---|"]
        for label, r in rows:
            k0 = num(r, f"val_{key}_k0")
            k1, k2, k4 = (num(r, f"val_ema_{key}_k{k}") for k in (1, 2, 4))
            d41 = k4 - k1 if None not in (k1, k4) else None
            d40 = k4 - k0 if None not in (k0, k4) else None
            out.append(f"| {label} | {ep(r)} | {fmt(k0)} | {fmt(k1)} | {fmt(k2)} | {fmt(k4)} | "
                       f"{fmt(d41, True)} | {fmt(d40, True)} |")
        out.append("")
    out += ["### Stress copy (quality, K4 only: training does not log stress at K1/K2)", "",
            "| Run | Epoch | Normal K4 | Stress K4 | Stress − normal |", "|---|---|---|---|---|"]
    for label, r in rows:
        k4, s4 = num(r, "val_ema_quality_k4"), num(r, "val_ema_stress_quality_k4")
        d = s4 - k4 if None not in (k4, s4) else None
        out.append(f"| {label} | {ep(r)} | {fmt(k4)} | {fmt(s4)} | {fmt(d, True)} |")
    out.append("")
    return out


MODELS = [  # (model, [run folders of its seeds]) for the summary table
    ("ViT-L", ["fdzeolla-attempt11-k2b-t2-vitl-e80", "fdzeolla-attempt11-k2b-t2-vitl-e80-s1"]),
    ("ViT-L + imglr3", ["fdzeolla-attempt11-k2b-t2-vitl-imglr3-e80", "fdzeolla-attempt11-k2b-t2-vitl-imglr3-e80-s1"]),
    ("T2", ["fdzeolla-attempt11-k2b-t2-e80", "fdzeolla-attempt11-k2b-t2-e80-s1"]),
    ("imglr3", ["fdzeolla-attempt11-k2b-t2-imglr3-e80", "fdzeolla-attempt11-k2b-t2-imglr3-e80-s1"]),
    ("SPADE + T2 + imglr3 (C)", ["fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80", "fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80-s1"]),
    ("unetmid", ["fdzeolla-attempt11-k2b-unetmid-e80", "fdzeolla-attempt11-k2b-unetmid-e80-s1"]),
    ("U-Net SPADE", ["fdzeolla-attempt11-k2b-unetmid-spade-e80", "fdzeolla-attempt11-k2b-unetmid-spade-e80-s1"]),
    ("SPADE + T2 (B)", ["tant1-attempt11-k2b-t2-unetmid-spade-e80", "tant1-attempt11-k2b-t2-unetmid-spade-e80-s1"]),
    ("SPADE + imglr3 (A)", ["samc-attempt11-k2b-unetmid-spade-imglr3-e80", "samc-attempt11-k2b-unetmid-spade-imglr3-e80-s1"]),
    ("K2b-e80", ["fdzeolla-attempt11-k2b-e80", "fdzeolla-attempt11-k2b-e80-s1"]),
    ("one-step control", ["fdzeolla-attempt11-k2b-onestep-e80"]),
]


RUN_KSWEEP = {  # run folder -> its EMA ksweep folder (stressed IoU / clDice / BIoU only exist there)
    "fdzeolla-attempt11-k2b-t2-e80": "T2-e80-ema",
    "fdzeolla-attempt11-k2b-t2-e80-s1": "T2-e80-s1-ema",
    "fdzeolla-attempt11-k2b-t2-imglr3-e80": "imglr3-e80-ema",
    "fdzeolla-attempt11-k2b-t2-imglr3-e80-s1": "imglr3-e80-s1-ema",
    "fdzeolla-attempt11-k2b-onestep-e80": "onestep-e80-ema",
    "fdzeolla-attempt11-k2b-t2-vitl-e80": "vitl-e80-ema",
    "fdzeolla-attempt11-k2b-t2-vitl-e80-s1": "vitl-e80-s1-ema",
    "fdzeolla-attempt11-k2b-unetmid-spade-e80": "spade-e80-ema",
    "fdzeolla-attempt11-k2b-unetmid-spade-e80-s1": "spade-e80-s1-ema",
    "fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80": "spade-t2lr3-ema",
    "fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80-s1": "spade-t2lr3-s1-ema",
    "samc-attempt11-k2b-unetmid-spade-imglr3-e80": "spade-lr3-ema",
    "samc-attempt11-k2b-unetmid-spade-imglr3-e80-s1": "spade-lr3-s1-ema",
    "tant1-attempt11-k2b-t2-unetmid-spade-e80": "spade-t2-ema",
    "tant1-attempt11-k2b-t2-unetmid-spade-e80-s1": "spade-t2-s1-ema",
}


def compact():
    """One row per model: score, quality K0-K4, stress K4, K4 metrics normal and stress (completed seeds, mean)."""
    out = ["## Compact summary", "",
           f"One row per model: completed seeds only (epoch {FINAL_EPOCH}), mean over them, EMA, fold 0. "
           "Score = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4. K0 = H0.",
           "Stressed IoU / clDice / BIoU are not logged in training: they come from the EMA K-sweeps (§2) and are "
           "blank (–) until one exists; † = from fewer seeds than the rest of the row.", "",
           "| Model | Seeds | **Score** | K0 | K1 | K2 | K4 | Stress K4 | IoU K4 | clDice K4 | BIoU K4 "
           "| Stress IoU K4 | Stress clDice K4 | Stress BIoU K4 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for model, runs in MODELS:
        done = [(run, r) for run, r in ((run, last_ema_row(run)) for run in runs)
                if r is not None and int(r["epoch"]) >= FINAL_EPOCH]
        if not done:
            continue

        def mean(key):
            v = [num(r, key) for _, r in done]
            return None if None in v else sum(v) / len(v)

        q = [mean("val_quality_k0")] + [mean(f"val_ema_quality_k{k}") for k in (1, 2, 4)]
        s4 = mean("val_ema_stress_quality_k4")
        score = None if None in q[1:] + [s4] else 0.2 * q[1] + 0.2 * q[2] + 0.4 * q[3] + 0.2 * s4
        normal = [mean(f"val_ema_{key}_k4") for key in ("iou", "cldice", "biou")]
        sweeps = []
        for run, _ in done:
            path = os.path.join("ksweep", RUN_KSWEEP.get(run, "-"), "ksweep.json")
            if os.path.exists(path):
                sweeps.append(json.load(open(path))["sets"]["stress"]["plain"]["all"][4])
        mark = "†" if sweeps and len(sweeps) < len(done) else ""
        stress = [(fmt(sum(s[key] for s in sweeps) / len(sweeps)) + mark) if sweeps else "–"
                  for key in ("iou", "cldice", "biou")]
        rows.append((score or 0, f"| {model} | {len(done)} of {len(runs)} | **{fmt(score)}** | "
                     + " | ".join(fmt(x) for x in q + [s4] + normal) + " | " + " | ".join(stress) + " |"))
    out += [line for _, line in sorted(rows, key=lambda t: -t[0])]
    out.append("")
    return out


def part0():
    """Leaderboard-style summary: completed seeds only (epoch == FINAL_EPOCH), mean over seeds, EMA validation."""
    entries = []
    for model, runs in MODELS:
        done = [r for r in (last_ema_row(run) for run in runs) if r is not None and int(r["epoch"]) >= FINAL_EPOCH]
        if not done:
            continue

        def mean(key):
            v = [num(r, key) for r in done]
            return None if None in v else sum(v) / len(v)

        m = {(key, k): mean(f"val_{key}_k0" if k == 0 else f"val_ema_{key}_k{k}")
             for key, _ in METRICS for k in (0, 1, 2, 4)}
        s4 = mean("val_ema_stress_quality_k4")
        q = [m[("quality", k)] for k in (1, 2, 4)]
        score = None if None in q + [s4] else 0.2 * q[0] + 0.2 * q[1] + 0.4 * q[2] + 0.2 * s4
        entries.append((model, len(done), len(runs), m, s4, score))
    entries.sort(key=lambda e: -(e[5] or 0))
    out = ["## Summary (leaderboard layout)", "",
           f"Completed runs only (epoch {FINAL_EPOCH}), mean over the finished seeds, EMA validation on fold 0 (`history.csv`).",
           "Score = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4 (the leaderboard formula, quality). "
           "Training logs the stress copy only as quality at K4, so stressed IoU/clDice/BIoU and stress K1/K2 are not here "
           "(K-sweep section has them for the models that have one). K0 = H0.", "",
           "| Model | Seeds | Score | K | Quality | IoU | clDice | BIoU | Stress quality |",
           "|---|---|---|---|---|---|---|---|---|"]
    for model, n, total, m, s4, score in entries:
        rows = [(str(k), {key: m[(key, k)] for key, _ in METRICS}, s4 if k == 4 else None, False) for k in (0, 1, 2, 4)]
        for a, b in ((4, 1), (4, 0)):
            d = {key: (None if None in (m[(key, a)], m[(key, b)]) else m[(key, a)] - m[(key, b)]) for key, _ in METRICS}
            rows.append((f"K{a}−K{b}", d, None, True))
        for i, (k, vals, st, sign) in enumerate(rows):
            head = f"**{model}** | {n} of {total} | **{fmt(score)}**" if i == 0 else " | | "
            cells = " | ".join((f"**{fmt(vals[key], True)}**" if sign else fmt(vals[key])) for key, _ in METRICS)
            out.append(f"| {head} | {k} | {cells} | {fmt(st) if st is not None else ''} |")
    out.append("")
    return out


def part2():
    found = []
    for label, d in KSWEEPS:
        path = os.path.join("ksweep", d, "ksweep.json")
        if os.path.exists(path):
            found.append((label, d, json.load(open(path))))
    missing = [label for label, d in KSWEEPS if label not in {f[0] for f in found}]
    out = ["## 2. K-sweep: K0..K8, all fold-0 tiles and the stress copy (`ksweep.py`)", "",
           "plain = normal loop; reset = memory z re-initialized before every step; "
           "no-feedback = every step gets y0 instead of y_t.",
           "Not available yet: " + (", ".join(missing) if missing else "none") + ".", ""]
    ks = range(9)
    for set_name, title in (("ordinary", "All tiles"), ("stress", "Stress copy")):
        for key, name in METRICS:
            out += [f"### {title}: {name} by K", "",
                    "| Model | " + " | ".join(f"K{k}" for k in ks) + " | K4−K1 |",
                    "|---|" + "---|" * (len(ks) + 1)]
            for label, _, j in found:
                v = [x[key] for x in j["sets"][set_name]["plain"]["all"]]
                out.append(f"| {label} | " + " | ".join(fmt(x) for x in v) + f" | {fmt(v[4] - v[1], True)} |")
            out.append("")
    out += ["### Interventions at K4 (quality)", "",
            "| Model | Set | plain K4 | reset K4 | Δ reset | no-feedback K4 | Δ no-feedback |",
            "|---|---|---|---|---|---|---|"]
    for label, _, j in found:
        for set_name in ("ordinary", "stress"):
            s = j["sets"][set_name]
            p, r, n = (s[i]["all"][4]["quality"] for i in ("plain", "reset", "nofb"))
            out.append(f"| {label} | {set_name} | {fmt(p)} | {fmt(r)} | {fmt(r - p, True)} | {fmt(n)} | {fmt(n - p, True)} |")
    out.append("")
    out += ["### SPADE state ablation (C, quality K0..K4)", "",
            "state-frozen = the U-Net's SPADE input stays the step-1 state (y0, z0), so E is fixed at E_1; "
            "spade-off = gamma = beta = 0 at every step (E image-only). Same frozen EMA weights; ksweep run to K4 only.", "",
            "| Model | Set | Mode | K0 | K1 | K2 | K3 | K4 | K4−K1 | Δ K4 vs plain | BIoU K4 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, d in SPADE_ABL:
        path = os.path.join("ksweep", d, "ksweep.json")
        if not os.path.exists(path):
            out.append(f"| {label} | – | not available | | | | | | | | |")
            continue
        sets = json.load(open(path))["sets"]
        for set_name in ("ordinary", "stress"):
            p4 = sets[set_name]["plain"]["all"][4]["quality"]
            for mode in ("plain", "spade_frozen", "spade_off"):
                v = sets[set_name][mode]["all"]
                q = [x["quality"] for x in v]
                delta = "–" if mode == "plain" else fmt(q[4] - p4, True)
                out.append(f"| {label} | {set_name} | { {'spade_frozen': 'state-frozen', 'spade_off': 'spade-off'}.get(mode, mode)} | " + " | ".join(fmt(x) for x in q)
                           + f" | {fmt(q[4] - q[1], True)} | {delta} | {fmt(v[4]['biou'])} |")
    out.append("")
    out += ["### By domain and stress family (quality, plain loop)", "",
            "| Model | Set | Group | K1 | K4 | K4−K1 |", "|---|---|---|---|---|---|"]
    for label, _, j in found:
        for set_name in ("ordinary", "stress"):
            for tag, per_k in sorted(j["sets"][set_name]["plain"].items()):
                if tag == "all":
                    continue
                k1, k4 = per_k[1]["quality"], per_k[4]["quality"]
                out.append(f"| {label} | {set_name} | {tag} | {fmt(k1)} | {fmt(k4)} | {fmt(k4 - k1, True)} |")
    out.append("")
    return out


if __name__ == "__main__":
    print("\n".join(compact() + part0() + part1() + part2()))
