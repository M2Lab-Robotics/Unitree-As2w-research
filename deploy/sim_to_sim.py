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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--command", type=float, nargs=3, default=[0, 0, 0])
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or not np.isfinite(args.command).all():
        parser.error("Duration and commands must be finite; duration must be positive")
    cfg = load_config(args.config)
    runtime = PolicyRuntime(args.policy, cfg)
    model = mujoco.MjModel.from_xml_path(str(ROOT / cfg["scene"]))
    model.opt.timestep = cfg["dt"]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("drop").id)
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
        if step % cfg["decimation"] == 0:
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, base, vel, 1)
            q_des, dq_des = runtime.step(data.qpos[qadr], data.qvel[dadr],
                                        data.xquat[base], vel[:3], args.command)
        # Recompute feedback torques every physics tick, not just every policy tick.
        data.qfrc_applied[:] = 0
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
                      "finite_state": True, "policy": str(args.policy)}))


if __name__ == "__main__":
    main()
