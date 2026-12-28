"""Offline deployment checks. Never open DDS or load a hardware mapping for a real robot."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deploy.common.bundle import resolve_policy_bundle
from deploy.common.config import ROOT, load_config
from deploy.common.runtime import PolicyRuntime

TEST_BIN = ROOT / ".deps/build-cpp/as2w_control_test"
FIELDS = ("observation", "raw_action", "q_des", "dq_des")


def sample_states(cfg):
    """Ten distinct samples, followed by a reset and replay of the first sample."""
    joints = np.arange(16)
    for tick in [*range(10), 0]:
        phase = joints * .3 + tick * .25
        yield dict(q=(cfg["default_dof_pos"] + .08 * np.sin(phase)).tolist(),
                   dq=(.3 * np.cos(phase)).tolist(), quaternion=[1., .01 * tick, -.03, .02],
                   gyro=[.01 * tick, -.05, .15], command=[.3 + .03 * tick, .02, -.05],
                   reset=tick == 0)


def compare(runtime, states, cpp=None):
    if cpp is not None and len(cpp) != len(states):
        raise ValueError("Unexpected C++ output length")
    errors = dict.fromkeys(FIELDS, 0.)
    for tick, state in enumerate(states):
        if state["reset"]:
            runtime.reset()
        args = [state[k] for k in ("q", "dq", "quaternion", "gyro", "command")]
        frame = runtime.observation(*args)
        q_des, dq_des = runtime.step(*args)
        obs = frame if runtime.history_frames == 1 else runtime.history
        values = (obs.ravel(), runtime.previous_action, q_des, dq_des)
        for key, value in zip(FIELDS, values):
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite Python {key} at step {tick}")
            if cpp is None:
                continue
            actual = np.asarray(cpp[tick][key], dtype=float)
            if actual.shape != value.shape or not np.isfinite(actual).all():
                raise ValueError(f"Invalid C++ {key} at step {tick}")
            error = float(np.max(np.abs(actual - value)))
            if error >= 1e-5:
                raise ValueError(f"Step {tick}, {key} max absolute error {error:.8g} >= 1e-5")
            errors[key] = max(errors[key], error)
    return errors if cpp is not None else None


def check(bundle, config=None):
    policy, config = resolve_policy_bundle(bundle, config)
    cfg = load_config(config)
    runtime = PolicyRuntime(policy, cfg)
    states = list(sample_states(cfg))
    cpp = None
    if TEST_BIN.is_file():
        subprocess.run([TEST_BIN, policy, config, ROOT / "deploy/configs/hardware.sim.yaml"],
                       check=True, timeout=60)
        result = subprocess.run([TEST_BIN, "--json", policy, config], input=json.dumps(states),
                                text=True, stdout=subprocess.PIPE, check=True, timeout=60)
        cpp = json.loads(result.stdout)
    return dict(history_frames=runtime.history_frames, input_size=runtime.input_size,
                cpp="passed" if cpp is not None else "skipped (run deploy/cli.py build)",
                samples=len(states), max_abs_error=compare(runtime, states, cpp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        print("[CHECK]", json.dumps(check(args.bundle, args.config), allow_nan=False))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))
