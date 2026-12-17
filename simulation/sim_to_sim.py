"""Run the AS2W feedforward policy or a passive contact check in MuJoCo."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.common.config import DEFAULT_CONFIG, load_config
from deploy.common.runtime import PolicyRuntime
# Keep the original simulation imports available to existing callers.
from simulation.runner import (
    KeyboardTeleop, base_angular_velocity, base_body_velocity, load_scene,
    reset_robot_state, run_simulation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--passive", action="store_true", help="Gravity/contact test without a policy")
    parser.add_argument("--scene", type=Path, help="Override scene XML without changing the policy contract")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--keyboard", action="store_true", help="Enable interactive keyboard velocity teleop in viewer")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--command", type=float, nargs=3, default=[0, 0, 0])
    args = parser.parse_args()
    if (args.policy is None) == (not args.passive):
        parser.error("Choose exactly one of --policy or --passive")
    if args.keyboard and args.headless:
        parser.error("--keyboard cannot be used with --headless")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive")
    if args.seconds is None:
        args.seconds = float("inf") if args.keyboard else 10.0
    if not np.isfinite(args.command).all():
        parser.error("Duration and commands must be finite; duration must be positive")
    cfg = load_config(args.config)
    runtime = None if args.passive else PolicyRuntime(args.policy, cfg, allow_history=True)
    run_simulation(cfg, runtime, scene=args.scene, policy=args.policy, command=args.command,
                   headless=args.headless, keyboard=args.keyboard, seconds=args.seconds)


if __name__ == "__main__":
    main()
