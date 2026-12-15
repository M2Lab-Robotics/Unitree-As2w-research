"""Replay an exported AS2W HIMLoco policy in MuJoCo."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.common.runtime import gravity_in_body
from simulation.runner import run_simulation


class HimlocoPolicy:
    def __init__(self, directory):
        manifest = yaml.safe_load((directory / "policy.yaml").read_text())
        if manifest != json.loads((directory / "policy.json").read_text()):
            raise ValueError("policy.yaml and policy.json describe different exports")
        if manifest["format_version"] != 1 or manifest["task"] not in {"as2w", "as2w_rough"}:
            raise ValueError("Expected an AS2W HIMLoco format_version 1 export")

        inputs, outputs = manifest["input"], manifest["output"]
        if (inputs["frame_size"], inputs["history_frames"], inputs["history_order"]) != (57, 6, "newest_to_oldest"):
            raise ValueError("Expected six newest-first frames of 57 observations")
        self.fields = inputs["frame_fields"]
        expected_fields = [
            ("command_vx_vy_yaw_rate", 0, 3), ("body_angular_velocity", 3, 6),
            ("projected_gravity", 6, 9), ("joint_position_minus_default", 9, 25),
            ("joint_velocity", 25, 41), ("previous_action", 41, 57),
        ]
        if [(field["name"], field["start"], field["stop"]) for field in self.fields] != expected_fields:
            raise ValueError("Unexpected HIMLoco observation layout")
        if self.fields[3].get("zero_wheel_positions") is not True:
            raise ValueError("Expected zero wheel position observations")

        joints = manifest["joints"]
        names = [joint["name"] for joint in joints]
        expected_names = {f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR")
                          for joint in ("hip", "thigh", "calf", "foot")}
        expected_targets = ["velocity_rad_s" if name.endswith("_foot") else "position_rad" for name in names]
        if len(names) != 16 or set(names) != expected_names or [j["target"] for j in joints] != expected_targets:
            raise ValueError("Unexpected AS2W joint names or control targets")
        self.wheels = np.array([name.endswith("_foot") for name in names])
        self.action_scale = np.array([j["action_scale"] for j in joints])
        self.wheel_limits = np.array([j["urdf_velocity_limit_rad_s"] for j in joints])[self.wheels]
        self.obs_clip = float(inputs["clip_abs"])
        self.action_clip = float(outputs["postprocess_clip_abs"])
        self.default_pos = np.array([j["default_position_rad"] for j in joints])
        interval = float(manifest["policy_interval_s"])
        dt = 0.002  # AS2W HIMLoco training physics step.
        decimation = round(interval / dt)
        if decimation < 1 or not math.isclose(interval, decimation * dt):
            raise ValueError("Policy interval must be a positive multiple of the physics step")
        self.sim_config = {
            "scene": "as2w_model/scene_terrain.xml" if manifest["task"] == "as2w_rough" else "as2w_model/plane_terrain.xml",
            "initial_base_position": [0.0, 0.0, 0.5],
            "base_link": "base_link",
            "joint_names": names,
            "default_dof_pos": self.default_pos,
            "rl_kp": [j["kp"] for j in joints],
            "rl_kd": [j["kd"] for j in joints],
            "torque_limits": [j["urdf_effort_limit_nm"] for j in joints],
            "dt": dt,
            "decimation": decimation,
        }

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.model_path = directory / manifest["model"]
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])
        model_inputs, model_outputs = self.session.get_inputs(), self.session.get_outputs()
        for nodes, spec, width in ((model_inputs, inputs, 342), (model_outputs, outputs, 16)):
            if (len(nodes) != 1 or nodes[0].name != spec["name"] or nodes[0].type != "tensor(float)"
                    or len(nodes[0].shape) != 2 or nodes[0].shape[1] != width
                    or (isinstance(nodes[0].shape[0], int) and nodes[0].shape[0] != 1)):
                raise ValueError(f"ONNX signature differs from the export manifest for {spec['name']}")
        self.input_name = inputs["name"]
        self.history = np.zeros((6, 57), dtype=np.float32)
        self.previous_action = np.zeros(16, dtype=np.float32)

    def reset(self):
        self.history.fill(0)
        self.previous_action.fill(0)

    def step(self, q, dq, quaternion, gyro, command):
        position = q - self.default_pos
        position[self.wheels] = 0
        self.history[1:] = self.history[:-1]
        values = (command, gyro, gravity_in_body(quaternion), position, dq, self.previous_action)
        for field, value in zip(self.fields, values, strict=True):
            self.history[0, field["start"]:field["stop"]] = value * np.asarray(field["scale"])
        if not np.isfinite(self.history[0]).all():
            raise ValueError("Non-finite HIMLoco observation")
        np.clip(self.history[0], -self.obs_clip, self.obs_clip, out=self.history[0])
        (actions,) = self.session.run(None, {self.input_name: self.history.reshape(1, 342)})
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite HIMLoco action")
        self.previous_action[:] = np.clip(actions[0], -self.action_clip, self.action_clip)
        scaled = self.previous_action * self.action_scale
        q_des = self.default_pos.copy()
        q_des[~self.wheels] += scaled[~self.wheels]
        dq_des = np.zeros(16)
        dq_des[self.wheels] = np.clip(scaled[self.wheels], -self.wheel_limits, self.wheel_limits)
        return q_des, dq_des


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Directory containing policy.onnx, policy.yaml and policy.json")
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, help="Defaults to 10 in headless mode and unlimited in the viewer")
    parser.add_argument("--command", type=float, nargs=3, default=[0, 0, 0], metavar=("VX", "VY", "WZ"))
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive")
    if not np.isfinite(args.command).all():
        parser.error("--command must be finite")

    policy = HimlocoPolicy(args.bundle)
    if args.seconds is None:
        args.seconds = 10.0 if args.headless else math.inf
    run_simulation(policy.sim_config, policy, scene=args.scene, policy=policy.model_path,
                   command=args.command, headless=args.headless, keyboard=not args.headless,
                   seconds=args.seconds)


if __name__ == "__main__":
    main()
