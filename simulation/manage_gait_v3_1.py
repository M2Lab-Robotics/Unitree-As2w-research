"""Train V3.1 with an independent CPU evaluator and atomic checkpoint handoff."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np

from simulation.gait_selection import compare, read_grid
from simulation.manage_gait_v3 import BASE, ROOT, atomic

V3 = ROOT / "logs/rsl_rl/cts-v3-gait/2026-12-25_17-02-17/model_16000.pt"
SCHEDULE = (3000, 6000, 9000, 11000, 12500, 14000)


def write(path, data):
    atomic(path, json.dumps(data, indent=2, allow_nan=False))


def evaluate(ckpt, folder, holdout=False):
    folder.mkdir(parents=True, exist_ok=True)
    policy = folder / "policy.onnx"
    cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(
        [".venv-train/bin/python", "training/scripts/export_policy.py", str(ckpt), "--output", str(policy)],
        cwd=ROOT,
        env=cpu,
        check=True,
        timeout=120,
    )
    path = folder / ("holdout.jsonl" if holdout else "quick.jsonl")
    command = [sys.executable, "-m", "simulation.eval_gait_v3", str(policy), "--diagnostics"]
    result = subprocess.run(
        command + (["--holdout"] if holdout else []),
        cwd=ROOT,
        env=cpu,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=1800,
    )
    atomic(path, result.stdout)
    rows = read_grid(path, holdout)
    if rows[0]["model"] != hashlib.sha256(policy.read_bytes()).hexdigest():
        raise ValueError("Unexpected ONNX digest")
    return rows


def summarize(rows):
    out = {
        "policy_lr_asym": rows[0]["policy_lr_asym"],
        "mirror_rms": float(np.sqrt(np.mean([r["mirror_rms"] ** 2 for r in rows]))),
        "stand_leg_rms": median(r["leg_rms"] for r in rows if r["case"][0] == "stand"),
    }
    for h in (12, 16, 20):
        group = [r for r in rows if r["case"][3] == h]
        if not group:
            continue
        stats = {"failures": sum(not r["success"] for r in group)}
        for key in (
            "peak_abs_yaw_deg",
            "peak_abs_y_m",
            "final_abs_yaw_deg",
            "final_abs_y_m",
            "pass2_abs_yaw_deg",
            "pass2_abs_y_m",
            "pitch_peak_0",
            "pitch_peak_25",
        ):
            values = [r[key] for r in group if r[key] is not None]
            if values:
                stats[key] = {
                    "n": len(values),
                    "median": median(values),
                    "p95": float(np.percentile(values, 95)),
                }
        out[f"{h}cm"] = stats
    return out


def dual(v2, v3, rows):
    a, b = compare(v2, rows, True), compare(v3, rows, True)
    pairs = [
        (x, y)
        for x, y in zip(v3, rows, strict=True)
        if x["case"][3] in (12, 16) and x["success"] and y["success"]
    ]
    medians = {}
    for k in ("peak_abs_yaw_deg", "peak_abs_y_m"):
        values = [[pair[i].get(k) for pair in pairs] for i in (0, 1)]
        if pairs and all(v is not None and np.isfinite(v) for group in values for v in group):
            medians[k] = [median(group) for group in values]
    gates = {
        "v2": a["eligible"],
        "passes": b["passes"][1] >= 37,
        "drift": None not in b["drift"] and b["drift"][1] <= b["drift"][0],
        "groups": all(
            s[k][1] <= s[k][0]
            for name, s in b["groups"].items()
            if not name.startswith("20cm")
            for k in ("fell", "lateral_exit")
        ),
        "alignment": len(pairs) >= 5
        and len(medians) == 2
        and all(y <= x for x, y in medians.values())
        and any(y < x for x, y in medians.values()),
    }
    return {
        "eligible": all(gates.values()),
        "gates": gates,
        "common": len(pairs),
        "alignment": medians,
        "v2": a,
        "v3_comparison": b,
        "diagnostics": {k: summarize(r) for k, r in (("v2", v2), ("v3", v3), ("candidate", rows))},
    }


def previous(run, it):
    return max((n for n in checkpoints(run) if n < it), default=None)


def checkpoints(run):
    return sorted(int(p.stem[6:]) for p in run.glob("model_*.pt") if p.stem[6:].isdigit())


def rank(report, it):
    exits = sum(s["lateral_exit"][1] for s in report["groups"].values())
    drift = report["drift"][1]
    return [-report["passes"][1], exits, drift if drift is not None else 1e9, it]


def monitor(run):
    start = int((run / "start_iteration").read_text())
    if start == 15000:
        return
    folder = run / "evaluation"
    baseline = evaluate(BASE, folder / "v2")
    reports = {}

    def score(it):
        if it not in reports:
            rows = evaluate(run / f"model_{it}.pt", folder / str(it))
            result = compare(baseline, rows)
            result.update(rank=rank(result, it), diagnostics=summarize(rows))
            write(run / f"decision_{it}.json", result)
            reports[it] = result
        return reports[it]

    for it in SCHEDULE:
        if it < start:
            continue
        while not (run / f"model_{it}.pt").exists():
            if (run / "training_finished").exists() or (run / "STOP").exists():
                break
            time.sleep(5)
        if not (run / f"model_{it}.pt").exists():
            continue
        decision = score(it)
        if it >= 6000 and decision["severe"]:
            prev = previous(run, it)
            if prev is not None and score(prev)["severe"]:
                atomic(run / "STOP", f"severe regression {prev} and {it}")
                break
    while not (run / "training_finished").exists():
        time.sleep(2)
    last = max(checkpoints(run))
    score(last)
    choices = [v["rank"] for v in reports.values() if not v["severe"]]
    result = {"candidate": None, "eligible": False, "last": last, "steps": (last + 1) * 98304}
    if choices:
        chosen = min(choices)[-1]
        result.update(
            candidate=chosen,
            **dual(
                evaluate(BASE, folder / "v2", True),
                evaluate(V3, folder / "v3", True),
                evaluate(run / f"model_{chosen}.pt", folder / str(chosen), True),
            ),
        )
    write(run / "selection.json", result)


def main(command):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with tempfile.TemporaryDirectory() as root:
        marker = Path(root) / "run"
        env = dict(os.environ, AS2W_V31_RUN_FILE=str(marker), AS2W_V31_START=str(time.monotonic()))
        train = subprocess.Popen(
            ["timeout", "--signal=KILL", "86400", *command], env=env, cwd=ROOT, start_new_session=True
        )
        run = watcher = None
        try:
            while train.poll() is None:
                if watcher is None and marker.exists():
                    run = Path(marker.read_text())
                    watcher = subprocess.Popen(
                        [sys.executable, "-m", "simulation.manage_gait_v3_1", "--watch", str(run)], cwd=ROOT
                    )
                if watcher and watcher.poll() not in (None, 0):
                    atomic(run / "STOP", "evaluation failed")
                    break
                time.sleep(2)
            if train.wait() != 0 or not marker.exists():
                raise RuntimeError("Training failed or exceeded 24 h")
            run = Path(marker.read_text())
            (run / "training_finished").touch()
            if watcher is None:
                monitor(run)
            elif watcher.wait() != 0:
                raise RuntimeError("Evaluation failed")
        finally:
            if train.poll() is None:
                if run:
                    atomic(run / "STOP", "supervisor interrupted")
                    train.wait()
                else:
                    os.killpg(train.pid, signal.SIGTERM)
            if watcher and watcher.poll() is None:
                watcher.terminate()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--watch"]:
        monitor(Path(sys.argv[2]))
    else:
        main(sys.argv[1:])
