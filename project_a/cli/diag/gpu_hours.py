"""Training GPU-hours and peak training memory per run (handout: report training GPU-hours and peak memory).

Read-only, stdlib only. Scans training logs (<name>.<jobid>.log), maps each to its run through the
"Saved weights/<run>/fold" lines, takes the GPU model (nvidia-smi line) and the largest "peak mem X GiB",
and sums SGE wall-clock time (qacct ru_wallclock) over all jobs of the run (resubmits included).
One GPU per job, so wall-clock hours = GPU-hours.

On SCC, from the team runs/ folder:
  python3 .../diag/gpu_hours.py logs [RUN_SUBSTRING ...]   > gpu_hours.tsv
"""
import re
import subprocess
import sys
from pathlib import Path

SAVED = re.compile(r"Saved weights/([^/]+)/fold(\d+)/refiner")
PEAK = re.compile(r"peak mem ([\d.]+) GiB")
GPU = re.compile(r"^(NVIDIA [^,]+|Tesla [^,]+), \d+ MiB", re.M)


def wallclock(job):
    try:
        out = subprocess.run(["qacct", "-j", job], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.findall(r"ru_wallclock\s+(\d+)", out)
    return sum(int(v) for v in m) if m else None


def main():
    logs = Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
    wanted = sys.argv[2:]
    runs = {}
    for f in sorted(logs.glob("*.log")):
        job = f.stem.rsplit(".", 1)[-1]
        if not job.isdigit():
            continue
        text = f.read_text(errors="replace")
        saved = SAVED.findall(text)
        if not saved:
            continue                                   # not a training log
        run = f"{saved[0][0]}/fold{saved[0][1]}"
        if wanted and not any(w in run for w in wanted):
            continue
        r = runs.setdefault(run, {"jobs": [], "gpus": set(), "peak": 0.0, "epochs": 0})
        r["jobs"].append(job)
        r["gpus"].update(g.replace("NVIDIA ", "") for g in GPU.findall(text))
        r["peak"] = max([r["peak"]] + [float(v) for v in PEAK.findall(text)])
        r["epochs"] += len(re.findall(r"^epoch \d+/\d+:", text, re.M))
    print("run\tjobs\tepochs_logged\tgpu_hours\tgpus\tpeak_train_mem_gib")
    for run, r in sorted(runs.items()):
        secs = [wallclock(j) for j in r["jobs"]]
        hours = sum(s for s in secs if s) / 3600
        missing = "" if all(secs) else f" (+{sum(s is None for s in secs)} jobs without accounting)"
        print(f"{run}\t{','.join(r['jobs'])}\t{r['epochs']}\t{hours:.1f}{missing}\t{'/'.join(sorted(r['gpus']))}\t"
              f"{r['peak']:.1f}")


if __name__ == "__main__":
    main()
