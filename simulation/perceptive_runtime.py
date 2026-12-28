"""Simulation-only runtime adapter for the V4.0a 716-dim Perceptive CTS ONNX contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from deploy.common.config import HISTORY_FRAMES, config_digest
from deploy.common.runtime import gravity_in_body
from simulation.mujoco_scanner import MuJoCoHeightScanner, SCAN_DIM

V4_CONTRACT = "as2w-perceptive-716-v1"
OBS_DIM = 342 + 2 * SCAN_DIM


class PerceptivePolicyRuntime:
    """Standalone V4 adapter; leaves deploy/common/runtime.py untouched (rejects V4 bundles)."""

    def __init__(self, policy_path: Path, config: dict, *, map_mode: str = "normal"):
        import onnxruntime as ort

        self.config = config
        self.map_mode = map_mode
        policy_path = Path(policy_path)
        metadata = json.loads(policy_path.with_suffix(".json").read_text())
        if not isinstance(metadata, dict) or metadata.get("contract") != V4_CONTRACT:
            raise ValueError(f"Expected contract {V4_CONTRACT}")
        if metadata.get("config_sha256") != config_digest(config):
            raise ValueError("Policy metadata and deployment configuration differ")
        if metadata.get("policy_sha256") != hashlib.sha256(policy_path.read_bytes()).hexdigest():
            raise ValueError("Policy file checksum differs from its metadata")
        if metadata.get("inputs") != OBS_DIM or metadata.get("outputs") != 16:
            raise ValueError("Invalid V4 input/output dimensions in metadata")
        if metadata.get("history_frames") != HISTORY_FRAMES:
            raise ValueError("Invalid V4 history frame count")
        if metadata.get("grid_ordering") != "xy" or metadata.get("grid_shape") != [11, 17]:
            raise ValueError("Invalid V4 grid specification")
        self.metadata = metadata
        self.blind = bool(metadata.get("blind", False))
        self.history_frames = HISTORY_FRAMES
        self.input_size = OBS_DIM
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy_path), opts, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (
            len(inputs) != 1
            or len(outputs) != 1
            or inputs[0].shape != [1, OBS_DIM]
            or outputs[0].shape != [1, 16]
            or inputs[0].type != "tensor(float)"
            or outputs[0].type != "tensor(float)"
        ):
            raise ValueError(f"Expected a float32 ONNX policy [1,{OBS_DIM}] -> [1,16]")
        self.input_name = inputs[0].name
        self.scanner: MuJoCoHeightScanner | None = None
        self._data = None
        self.reset()

    def bind_mujoco(self, model, data) -> None:
        self.scanner = MuJoCoHeightScanner(model, base_name=self.config["base_link"])
        self._data = data

    def reset(self) -> None:
        self.previous_action = np.zeros(16, dtype=np.float32)
        self.filtered_action = np.zeros(16, dtype=np.float32)
        self.history: np.ndarray | None = None
        self.last_scan: np.ndarray | None = None

    def observation(self, q, dq, quaternion, angular_velocity, command) -> np.ndarray:
        cfg = self.config
        pos = np.asarray(q, dtype=np.float32) - cfg["default_dof_pos"]
        pos[cfg["wheel_indices"]] = 0
        limit = cfg["clip_obs"]
        clip = lambda value: np.clip(np.asarray(value), -limit, limit)
        obs = np.concatenate(
            [
                clip(angular_velocity) * cfg["ang_vel_scale"],
                clip(gravity_in_body(quaternion)),
                clip(command) * cfg["commands_scale"],
                clip(pos) * cfg["dof_pos_scale"],
                clip(dq) * cfg["dof_vel_scale"],
                clip(self.previous_action),
            ]
        ).astype(np.float32)
        if obs.shape != (57,) or not np.isfinite(obs).all():
            raise ValueError("Invalid proprioception observation")
        return obs.reshape(1, 57)

    def infer_raw(self, obs_716: np.ndarray) -> np.ndarray:
        raw = self.session.run(None, {self.input_name: obs_716.reshape(1, OBS_DIM).astype(np.float32)})[0].reshape(16)
        if not np.isfinite(raw).all():
            raise ValueError("Policy emitted non-finite actions")
        return raw

    def step_with_scan(self, q, dq, quaternion, angular_velocity, command, scan_374: np.ndarray):
        obs = self.observation(q, dq, quaternion, angular_velocity, command)
        if self.history is None:
            self.history = np.repeat(obs, self.history_frames, axis=0)
        else:
            self.history[1:] = self.history[:-1]
            self.history[0] = obs[0]
        scan = np.asarray(scan_374, dtype=np.float32).reshape(2 * SCAN_DIM)
        if self.blind:
            scan = np.zeros_like(scan)
        self.last_scan = scan.copy()
        full = np.concatenate((self.history.reshape(-1), scan))[None, :]
        raw = self.infer_raw(full)
        cfg = self.config
        self.previous_action = raw.copy()
        alpha = 1 - np.exp(-2 * np.pi * np.asarray(cfg["filter_cutoff_hz"]) * cfg["control_dt"])
        self.filtered_action = alpha * raw + (1 - alpha) * self.filtered_action
        action = np.clip(self.filtered_action, cfg["clip_actions_lower"], cfg["clip_actions_upper"])
        q_des = np.asarray(cfg["default_dof_pos"]).copy()
        q_des[:12] += action[:12] * np.asarray(cfg["action_scale"])[:12]
        dq_des = np.zeros(16)
        dq_des[12:] = action[12:] * np.asarray(cfg["action_scale"])[12:]
        return q_des, dq_des

    def step(self, q, dq, quaternion, angular_velocity, command):
        if self.blind:
            scan = np.zeros(2 * SCAN_DIM, dtype=np.float32)
        else:
            if self.scanner is None or self._data is None:
                raise RuntimeError("Call bind_mujoco(model, data) before step() on non-blind V4 runtime")
            scan = self.scanner.scan_vector(self._data, mode=self.map_mode)
        return self.step_with_scan(q, dq, quaternion, angular_velocity, command, scan)
