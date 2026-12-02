"""Run the same exported AS2W policy and control contract in MuJoCo."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import numpy as np
from deploy.common.runtime import ROOT, DEFAULT_CONFIG, load_config, PolicyRuntime, pd_torque


def load_scene(config, scene=None):
    path = Path(scene) if scene else ROOT / config["scene"]
    model = mujoco.MjModel.from_xml_path(str(path.resolve()))
    model.opt.timestep = config["dt"]
    data = mujoco.MjData(model)
    base = model.body(config["base_link"]).id
    root = model.joint("root")
    if model.jnt_type[root.id] != mujoco.mjtJoint.mjJNT_FREE or model.jnt_bodyid[root.id] != base:
        raise ValueError("Expected a free root joint on base_link")
    root_qadr = int(root.qposadr[0])
    data.qpos[root_qadr:root_qadr+3] = config.get("initial_base_position", [0, 0, 0.6])
    data.qpos[root_qadr+3:root_qadr+7] = [1, 0, 0, 0]
    qadr = [model.joint(n).qposadr[0] for n in config["joint_names"]]
    data.qpos[qadr] = config["default_dof_pos"]
    # Keep terrain visible when collision geometry group 0 is hidden in the viewer.
    model.geom_group[model.geom_bodyid == 0] = 2
    mujoco.mj_forward(model, data)
    return model, data


def base_angular_velocity(model, data, base_id):
    """Return base angular velocity in the geometric base_link frame (xmat), not the rotated inertia frame."""
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, base_id, vel, 1)
    return vel[:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--passive", action="store_true", help="Gravity/contact test without a policy")
    parser.add_argument("--scene", type=Path, help="Override scene XML without changing the policy contract")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--command", type=float, nargs=3, default=[0, 0, 0])
    args = parser.parse_args()
    if (args.policy is None) == (not args.passive):
        parser.error("Choose exactly one of --policy or --passive")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or not np.isfinite(args.command).all():
        parser.error("Duration and commands must be finite; duration must be positive")
    cfg = load_config(args.config)
    runtime = None if args.passive else PolicyRuntime(args.policy, cfg)
    model, data = load_scene(cfg, args.scene)
    qadr = [model.joint(n).qposadr[0] for n in cfg["joint_names"]]
    dadr = [model.joint(n).dofadr[0] for n in cfg["joint_names"]]
    base = model.body(cfg["base_link"]).id
    data.qpos[qadr] = cfg["default_dof_pos"]
    mujoco.mj_forward(model, data)
    max_contacts = 0
    warnings = 0
    q_des, dq_des = np.asarray(cfg["default_dof_pos"]), np.zeros(16)
    def advance(step):
        nonlocal q_des, dq_des, max_contacts, warnings
        if runtime is not None and step % cfg["decimation"] == 0:
            ang_vel = base_angular_velocity(model, data, base)
            q_des, dq_des = runtime.step(data.qpos[qadr], data.qvel[dadr],
                                        data.xquat[base], ang_vel, args.command)
        # Recompute feedback torques every physics tick, not just every policy tick.
        data.qfrc_applied[:] = 0
        if runtime is not None:
            data.qfrc_applied[dadr] = pd_torque(cfg, data.qpos[qadr], data.qvel[dadr], q_des, dq_des)
        old_time = data.time
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if data.time <= old_time or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError("MuJoCo diverged or reset")
        warnings = sum(w.number for w in data.warning)
        if warnings:
            raise RuntimeError("MuJoCo emitted a numerical warning")
        max_contacts = max(max_contacts, data.ncon)
    steps = math.ceil(args.seconds/cfg["dt"])
    completed = 0
    if args.headless:
        for i in range(steps):
            advance(i)
            completed += 1
    else:
        from mujoco import viewer
        with viewer.launch_passive(model, data) as window:
            with window.lock():
                window.cam.lookat[:] = [0, 0, 0.3]
                window.cam.distance = 1.8
                window.opt.geomgroup[0] = 0
            deadline = time.monotonic()
            for i in range(steps):
                if not window.is_running():
                    break
                advance(i)
                completed += 1
                window.sync()
                deadline += cfg["dt"]
                time.sleep(max(0, deadline-time.monotonic()))
    print(json.dumps({"steps": completed, "simulated_seconds": float(data.time),
                      "max_contacts": max_contacts, "base_z": float(data.xpos[base, 2]),
                      "finite_state": True, "policy": str(args.policy) if args.policy else None,
                      "scene": str(args.scene or cfg["scene"]), "passive": args.passive}))


if __name__ == "__main__":
    main()
