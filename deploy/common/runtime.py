"""Shared AS2W observation/action contract for MuJoCo and SDK deployment.

Adapted from LocoWheeledLegged's deployment and low-pass actions, and rl_sar's
robot_lab policy config. RobotLab supplies the leg-position/wheel-velocity split.
Original source files and revisions are recorded in docs/imported-files.json.
"""

from pathlib import Path
import hashlib
import json
import math

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "deploy/configs/as2w.yaml"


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


def gravity_in_body(quaternion):
    """Inverse-rotate world gravity [0,0,-1]; input quaternion is wxyz."""
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(q).all() or norm < 1e-6:
        raise ValueError("Invalid IMU quaternion")
    w, x, y, z = q / norm
    return np.array([2 * (w*y - x*z), -2 * (w*x + y*z), 2*(x*x+y*y)-1], dtype=np.float32)


class PolicyRuntime:
    def __init__(self, policy_path, config):
        import onnxruntime as ort
        self.config = config
        policy_path = Path(policy_path)
        metadata = json.loads(policy_path.with_suffix(".json").read_text())
        if metadata["config_sha256"] != config_digest(config):
            raise ValueError("Policy metadata and deployment configuration differ")
        if metadata["policy_sha256"] != hashlib.sha256(policy_path.read_bytes()).hexdigest():
            raise ValueError("Policy file checksum differs from its metadata")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy_path), opts, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape != [1, 57] or outputs[0].shape != [1, 16]:
            raise ValueError("Expected a stateless ONNX policy [1,57] -> [1,16]")
        self.input_name = inputs[0].name
        self.reset()

    def reset(self):
        self.previous_action = np.zeros(16, dtype=np.float32)
        self.filtered_action = np.zeros(16, dtype=np.float32)

    def observation(self, q, dq, quaternion, angular_velocity, command):
        cfg = self.config
        pos = np.asarray(q, dtype=np.float32) - cfg["default_dof_pos"]
        pos[cfg["wheel_indices"]] = 0
        limit = cfg["clip_obs"]
        clip = lambda value: np.clip(np.asarray(value), -limit, limit)
        # Isaac Lab ObservationManager clips each unscaled term before scaling.
        obs = np.concatenate([
            clip(angular_velocity) * cfg["ang_vel_scale"], clip(gravity_in_body(quaternion)),
            clip(command) * cfg["commands_scale"], clip(pos) * cfg["dof_pos_scale"],
            clip(dq) * cfg["dof_vel_scale"], clip(self.previous_action),
        ]).astype(np.float32)
        if obs.shape != (57,) or not np.isfinite(obs).all():
            raise ValueError("Invalid observation")
        return obs.reshape(1, 57)

    def step(self, q, dq, quaternion, angular_velocity, command):
        obs = self.observation(q, dq, quaternion, angular_velocity, command)
        raw = self.session.run(None, {self.input_name: obs})[0].reshape(16)
        if not np.isfinite(raw).all():
            raise ValueError("Policy emitted non-finite actions")
        cfg = self.config
        # Isaac Lab last_action is the policy's raw action, before ActionTerm filtering/clipping.
        self.previous_action = raw.copy()
        alpha = 1 - np.exp(-2*np.pi*np.asarray(cfg["filter_cutoff_hz"])*cfg["control_dt"])
        self.filtered_action = alpha*raw + (1-alpha)*self.filtered_action
        action = np.clip(self.filtered_action, cfg["clip_actions_lower"], cfg["clip_actions_upper"])
        q_des = np.asarray(cfg["default_dof_pos"]).copy()
        q_des[:12] += action[:12] * np.asarray(cfg["action_scale"])[:12]
        dq_des = np.zeros(16)
        dq_des[12:] = action[12:] * np.asarray(cfg["action_scale"])[12:]
        return q_des, dq_des


def pd_torque(config, q, dq, q_des, dq_des):
    torque = np.asarray(config["rl_kp"])*(q_des-q) + np.asarray(config["rl_kd"])*(dq_des-dq)
    limits = np.asarray(config["torque_limits"])
    return np.clip(torque, -limits, limits)


def remote_velocity_command(remote, limits=(1.0, 0.5, math.pi/4), deadband=0.1):
    """Go2W-style stick mapping from the upstream Python deployment, bounded for AS2W's task."""
    sticks = np.asarray([remote.ly, -remote.lx, -remote.rx], dtype=np.float64)
    if not np.isfinite(sticks).all():
        raise ValueError("Invalid remote controller input")
    sticks = np.clip(sticks, -1, 1)
    sticks[np.abs(sticks) < deadband] = 0
    return sticks * np.asarray(limits)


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
