"""Shared policy configuration and hardware validation for training and deployment."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "deploy/configs/as2w.yaml"
HISTORY_FRAMES = 6


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text())
    for key in ("joint_names", "rl_kp", "rl_kd", "default_dof_pos", "action_scale",
                "torque_limits", "clip_actions_lower", "clip_actions_upper", "filter_cutoff_hz"):
        if len(config[key]) != 16:
            raise ValueError(f"{key} must contain 16 entries")
    if len(set(config["joint_names"])) != 16 or config["wheel_indices"] != [12, 13, 14, 15]:
        raise ValueError("Expected 12 unique leg joints followed by four wheel joints")
    if config["num_observations"] != 57 or config["observations_history"]:
        raise ValueError("Only the local 57-input no-history contract is supported")
    if config["observations"] != ["ang_vel", "gravity_vec", "commands", "dof_pos", "dof_vel", "actions"]:
        raise ValueError("Observation term order differs from the training contract")
    if not math.isclose(config["dt"] * config["decimation"], config["control_dt"]):
        raise ValueError("Control period and physics decimation disagree")
    for key in ("rl_kp", "rl_kd", "default_dof_pos", "action_scale", "torque_limits", "filter_cutoff_hz"):
        if not np.isfinite(config[key]).all():
            raise ValueError(f"Non-finite config value: {key}")
    return config


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def validate_hardware(hw):
    if hw.get("verified") is not True:
        raise ValueError("AS2W hardware parameters have not been verified")
    for name in ("motor_indices", "motor_signs", "position_offsets", "motor_modes", "damping_kd"):
        values = hw.get(name)
        if not isinstance(values, list) or len(values) != 16 or not np.isfinite(values).all():
            raise ValueError(f"Hardware {name} must contain 16 verified entries")
    indices = hw["motor_indices"]
    if len(set(indices)) != 16 or any(type(i) is not int or not 0 <= i < 35 for i in indices):
        raise ValueError("Motor indices must be unique integers in 0..34")
    if any(s not in (-1, 1) for s in hw["motor_signs"]):
        raise ValueError("Motor signs must be -1 or +1")
    for name in ("mode_pr", "mode_machine"):
        if type(hw.get(name)) is not int or not 0 <= hw[name] <= 255:
            raise ValueError(f"Missing verified {name}")
    for name in ("state_timeout", "settle_seconds", "max_inference_seconds"):
        if not math.isfinite(hw.get(name, -1)) or hw[name] <= 0:
            raise ValueError(f"Invalid hardware {name}")
    if not hw.get("command_topic") or not hw.get("state_topic"):
        raise ValueError("Missing verified command/state topics")
    if any(type(v) is not int or not 0 <= v <= 255 for v in hw["motor_modes"]) or any(v < 0 for v in hw["damping_kd"]):
        raise ValueError("Invalid motor modes or damping coefficients")
