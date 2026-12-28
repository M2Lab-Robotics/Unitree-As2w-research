"""Train V4.0a Perceptive CTS with independent CPU snapshot evaluation and A/B promotion."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from simulation.gait_selection import (
    check_v4_retention,
    compare_v4_pair,
    rank_v4_dev,
    read_v4_grid,
    summarize_v4,
)
from simulation.manage_gait_v3 import ROOT, atomic

MONITOR_SCHEDULE = (1500, 6000, 9000, 11000, 12500, 14000)
SELECTION_SCHEDULE = (6000, 9000, 11000, 12500, 14000, 14999)
SCHEDULE = MONITOR_SCHEDULE
DEFAULT_BASELINE_9000 = ROOT / "policies/cts-v3-1-gait/2026-12-26_17-46-31_full15k/9000/policy.onnx"


def write(path: Path, data: dict) -> None:
    atomic(path, json.dumps(data, indent=2, allow_nan=False))


def checkpoints(run: Path) -> list[int]:
    return sorted(int(p.stem[6:]) for p in run.glob("model_*.pt") if p.stem[6:].isdigit())


def _cpu_env() -> dict[str, str]:
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def evaluate_policy(
    policy: Path,
    out_file: Path,
    *,
    mode: str = "sealed",
    map_mode: str = "normal",
    checkpoint_iter: int | None = None,
) -> list[dict]:
    """Evaluate an exported policy.onnx, reusing cached JSONL if it passes strict grid validation."""
    if out_file.exists():
        try:
            return read_v4_grid(out_file, mode=mode, expected_map_mode=map_mode)
        except ValueError:
            pass
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "simulation.eval_gait_v4", str(policy), f"--{mode}", "--map-mode", map_mode]
    if checkpoint_iter is not None:
        cmd.extend(["--checkpoint-iter", str(int(checkpoint_iter))])
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        env=_cpu_env(),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=3600,
    )
    atomic(out_file, result.stdout)
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def evaluate_checkpoint(
    ckpt: Path,
    folder: Path,
    mode: str = "dev",
    map_mode: str = "normal",
    checkpoint_iter: int | None = None,
) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    if checkpoint_iter is None and ckpt.stem.startswith("model_") and ckpt.stem[6:].isdigit():
        checkpoint_iter = int(ckpt.stem[6:])
    policy = folder / "policy.onnx"
    if not policy.exists():
        subprocess.run(
            [".venv-train/bin/python", "training/scripts/export_policy.py", str(ckpt), "--output", str(policy)],
            cwd=ROOT,
            env=_cpu_env(),
            check=True,
            timeout=120,
        )
    out_file = folder / f"{mode}_{map_mode}.jsonl"
    return evaluate_policy(policy, out_file, mode=mode, map_mode=map_mode, checkpoint_iter=checkpoint_iter)


def select_best_dev(run: Path, *, schedule=SELECTION_SCHEDULE) -> dict:
    """Select the best dev checkpoint using the fixed ranking rule."""
    eval_dir = run / "evaluation"
    available: dict[int, list[dict]] = {}
    if eval_dir.exists():
        for entry in eval_dir.iterdir():
            if not (entry.is_dir() and entry.name.isdigit()):
                continue
            dev_file = entry / "dev_normal.jsonl"
            if not dev_file.exists():
                continue
            it = int(entry.name)
            available[it] = read_v4_grid(dev_file, mode="dev", expected_map_mode="normal")
    scheduled = [it for it in schedule if it in available]
    schedule_complete = len(scheduled) == len(schedule)
    candidate_iters = scheduled if scheduled else sorted(available)
    if not candidate_iters:
        raise ValueError(f"No validated dev_normal.jsonl evaluations found under {eval_dir}")
    rankings = []
    for it in candidate_iters:
        rows = available[it]
        key = rank_v4_dev(rows, it, mode="dev")
        rankings.append({"iter": it, "rank_key": list(key), "summary": summarize_v4(rows)})
    rankings.sort(key=lambda item: tuple(item["rank_key"]))
    payload = {
        "run": str(run),
        "schedule": list(schedule),
        "candidates": candidate_iters,
        "schedule_complete": schedule_complete,
        "best_iter": rankings[0]["iter"],
        "rankings": rankings,
    }
    write(run / "dev_selection.json", payload)
    return payload


def monitor(run: Path) -> None:
    start = int((run / "start_iteration").read_text())
    if start >= 15000:
        return
    folder = run / "evaluation"
    for it in MONITOR_SCHEDULE:
        if it < start:
            continue
        while not (run / f"model_{it}.pt").exists():
            if (run / "training_finished").exists() or (run / "STOP").exists():
                break
            time.sleep(5)
        if not (run / f"model_{it}.pt").exists():
            continue
        rows = evaluate_checkpoint(
            run / f"model_{it}.pt",
            folder / str(it),
            mode="dev",
            checkpoint_iter=it,
        )
        write(run / f"decision_{it}.json", summarize_v4(rows))
    while not (run / "training_finished").exists():
        time.sleep(2)
    ckpts = checkpoints(run)
    if not ckpts:
        raise RuntimeError(f"No checkpoints found in {run}")
    last = max(ckpts)
    if not (run / f"decision_{last}.json").exists():
        rows = evaluate_checkpoint(
            run / f"model_{last}.pt",
            folder / str(last),
            mode="dev",
            checkpoint_iter=last,
        )
        write(run / f"decision_{last}.json", summarize_v4(rows))
    select_best_dev(run)


def compare_ab_runs(
    run_a: Path,
    run_b: Path,
    *,
    baseline_9000: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    """Run dev selection, V3.1-9000 retention check, and 3 sealed A/B comparisons."""
    sel_a = select_best_dev(run_a)
    sel_b = select_best_dev(run_b)
    k_a = int(sel_a["best_iter"])
    k_b = int(sel_b["best_iter"])
    common_ckpts = set(checkpoints(run_a)) & set(checkpoints(run_b))
    if not common_ckpts:
        raise ValueError(f"No common checkpoints between {run_a} and {run_b}")
    last = 14999 if 14999 in common_ckpts else max(common_ckpts)

    def sealed(run: Path, it: int) -> list[dict]:
        return evaluate_checkpoint(
            run / f"model_{it}.pt",
            run / "evaluation" / str(it),
            mode="sealed",
            map_mode="normal",
            checkpoint_iter=it,
        )

    a_last = sealed(run_a, last)
    b_last = sealed(run_b, last)
    a_kB = sealed(run_a, k_b)
    b_kB = sealed(run_b, k_b)
    a_kA = sealed(run_a, k_a)

    fixed_last = compare_v4_pair(a_last, b_last, mode="sealed", require_same_step=True)
    same_step_kB = compare_v4_pair(a_kB, b_kB, mode="sealed", require_same_step=True)
    dev_selected = compare_v4_pair(a_kA, b_kB, mode="sealed", require_same_step=False)

    base_path = baseline_9000 if baseline_9000 is not None else DEFAULT_BASELINE_9000
    retention = None
    if base_path is not None and Path(base_path).exists():
        base_rows = evaluate_policy(
            Path(base_path),
            run_b / "evaluation" / "baseline_9000" / "sealed_normal.jsonl",
            mode="sealed",
            map_mode="normal",
            checkpoint_iter=9000,
        )
        retention = check_v4_retention(b_kB, base_rows, mode="sealed")

    promoted = bool(
        fixed_last["perception_gain"]
        and same_step_kB["perception_gain"]
        and dev_selected["perception_gain"]
        and (retention is not None and retention["passed"])
    )
    report = {
        "run_a": str(run_a),
        "run_b": str(run_b),
        "k_a": k_a,
        "k_b": k_b,
        "last": last,
        "baseline_9000": str(base_path) if base_path is not None else None,
        "sealed_comparisons": {
            "fixed_last": fixed_last,
            "same_step_kB": same_step_kB,
            "dev_selected": dev_selected,
        },
        "retention": retention,
        "promoted": promoted,
    }
    target = out_path if out_path is not None else (run_b / "ab_promotion.json")
    write(target, report)
    return report


def main(command: list[str]) -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with tempfile.TemporaryDirectory() as root:
        marker = Path(root) / "run"
        env = dict(os.environ, AS2W_V4_RUN_FILE=str(marker), AS2W_V4_START=str(time.monotonic()))
        train = subprocess.Popen(
            ["timeout", "--signal=KILL", "86400", *command],
            env=env,
            cwd=ROOT,
            start_new_session=True,
        )
        run = watcher = None
        try:
            while train.poll() is None:
                if watcher is None and marker.exists():
                    run = Path(marker.read_text())
                    watcher = subprocess.Popen(
                        [sys.executable, "-m", "simulation.manage_gait_v4", "--watch", str(run)],
                        cwd=ROOT,
                    )
                if watcher and watcher.poll() not in (None, 0):
                    atomic(run / "STOP", "evaluation failed")
                    break
                time.sleep(2)
            if train.wait() != 0 or not marker.exists():
                raise RuntimeError("V4 training failed or exceeded 24 h")
            run = Path(marker.read_text())
            (run / "training_finished").touch()
            if watcher is None:
                monitor(run)
            elif watcher.wait() != 0:
                raise RuntimeError("V4 evaluation failed")
        finally:
            if train.poll() is None:
                if run:
                    atomic(run / "STOP", "supervisor interrupted")
                    train.wait()
                else:
                    os.killpg(train.pid, signal.SIGTERM)
            if watcher and watcher.poll() is None:
                watcher.terminate()


def _cli() -> None:
    if sys.argv[1:2] == ["--watch"]:
        monitor(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["--select-dev"]:
        payload = select_best_dev(Path(sys.argv[2]))
        print(json.dumps(payload, indent=2, allow_nan=False))
    elif sys.argv[1:2] == ["--compare-ab"]:
        parser = argparse.ArgumentParser(prog="manage_gait_v4 --compare-ab")
        parser.add_argument("--compare-ab", action="store_true")
        parser.add_argument("--run-a", type=Path, required=True)
        parser.add_argument("--run-b", type=Path, required=True)
        parser.add_argument("--baseline-9000", type=Path, default=None)
        parser.add_argument("--out", type=Path, default=None)
        args = parser.parse_args(sys.argv[1:])
        report = compare_ab_runs(
            args.run_a,
            args.run_b,
            baseline_9000=args.baseline_9000,
            out_path=args.out,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        main(sys.argv[1:])


if __name__ == "__main__":
    _cli()
