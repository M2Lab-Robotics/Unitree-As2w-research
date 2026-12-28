"""Supervise the two-rank training process and evaluate completed checkpoints on CPU."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from simulation.gait_selection import compare, read_grid

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "logs/rsl_rl/cts-v2-gait/2026-12-24_09-31-25_deploy_15k/model_14999.pt"


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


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
    command = [sys.executable, "-m", "simulation.eval_gait_v3", str(policy)]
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
    return read_grid(path, holdout)


def monitor(run, baseline):
    reports = {}
    start = int((run / "start_iteration").read_text())

    def score(it):
        if it not in reports:
            rows = evaluate(run / f"model_{it}.pt", run / "evaluation" / str(it))
            reports[it] = compare(baseline, rows)
            atomic(run / f"decision_{it}.json", json.dumps(reports[it], indent=2))
        return reports[it]

    for it in (16000, 17000, 18000):
        if it < start:
            continue
        while not (run / f"model_{it}.pt").exists():
            if (run / "training_finished").exists() or (run / "STOP").exists():
                break
            time.sleep(3)
        if not (run / f"model_{it}.pt").exists():
            break
        decision = score(it)
        if decision["severe"] and it - 250 >= start and score(it - 250)["severe"]:
            atomic(run / "STOP", "two severe regressions")
            break
        if it == 17000 and 16000 in reports and not (decision["benefit"] or reports[16000]["benefit"]):
            atomic(run / "STOP", "no improvement at 16000 or 17000")
            break
    while not (run / "training_finished").exists():
        time.sleep(2)
    last = max(int(p.stem.split("_")[1]) for p in run.glob("model_*.pt"))
    score(last)
    choices = [(d["rank"], it) for it, d in reports.items() if not d["severe"]]
    if not choices:
        atomic(run / "selection.json", json.dumps({"candidate": None}))
        return
    _, it = min(choices)
    base = evaluate(BASE, run / "evaluation" / "baseline", True)
    selected = evaluate(run / f"model_{it}.pt", run / "evaluation" / str(it), True)
    result = compare(base, selected, True)
    atomic(run / "selection.json", json.dumps(dict(candidate=it, **result), indent=2))


def main(command):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    # Run the clock independently of evaluation, even if an export or simulator stalls.
    with tempfile.TemporaryDirectory() as root:
        marker = Path(root) / "run"
        if not command:
            raise ValueError("Expected a training command")
        evaluate(BASE, Path(root) / "baseline")
        env = dict(os.environ, AS2W_V3_RUN_FILE=str(marker), AS2W_V3_START=str(time.monotonic()))
        train = subprocess.Popen(
            ["timeout", "--signal=KILL", "18000", *command], env=env, cwd=ROOT, start_new_session=True
        )
        watcher = None
        run = None
        try:
            while train.poll() is None:
                if watcher is None and marker.exists() and marker.read_text().strip():
                    run = Path(marker.read_text().strip())
                    baseline = run / "evaluation" / "baseline.jsonl"
                    baseline.parent.mkdir(exist_ok=True)
                    atomic(baseline, (Path(root) / "baseline/quick.jsonl").read_text())
                    watcher = subprocess.Popen(
                        [sys.executable, "-m", "simulation.manage_gait_v3", "--watch", str(run)],
                        cwd=ROOT,
                    )
                if watcher is not None and watcher.poll() is not None:
                    atomic(run / "STOP", "evaluation failed")
                    break
                time.sleep(2)
            if train.wait() != 0 or run is None:
                raise RuntimeError("Training exited abnormally, keep the last complete checkpoint")
            (run / "training_finished").touch()
            if watcher.wait() != 0:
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
        directory = Path(sys.argv[2])
        monitor(directory, read_grid(directory / "evaluation/baseline.jsonl"))
    else:
        main(sys.argv[1:])
