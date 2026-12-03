"""Run the same exported AS2W policy and control contract in MuJoCo."""
import argparse
import json
import math
from pathlib import Path
import sys
import threading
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


def base_body_velocity(model, data, base_id):
    """Return [ang_vel(3), lin_vel(3)] in the geometric base_link frame (xmat), not the rotated inertia frame."""
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, base_id, vel, 1)
    return vel


def base_angular_velocity(model, data, base_id):
    """Return base angular velocity in the geometric base_link frame (xmat), not the rotated inertia frame."""
    return base_body_velocity(model, data, base_id)[:3]


class KeyboardTeleop:
    """Thread-safe keyboard velocity controller for MuJoCo viewer using conflict-free GLFW keycodes."""

    LIMITS = np.array([1.0, 0.5, 0.8], dtype=np.float64)
    STEPS = np.array([0.2, 0.1, 0.2], dtype=np.float64)

    # Conflict-free GLFW keycodes (avoids MuJoCo built-in letter/0-5/Space/Backspace shortcuts)
    KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
    KEY_KP8, KEY_KP2, KEY_KP4, KEY_KP6, KEY_KP7, KEY_KP9, KEY_KP5 = 328, 322, 324, 326, 327, 329, 325
    KEY_Z, KEY_X = 90, 88
    KEY_6, KEY_7, KEY_8, KEY_9 = 54, 55, 56, 57
    KEY_ENTER, KEY_KP_ENTER = 257, 335
    KEY_DELETE, KEY_HOME, KEY_END = 261, 268, 269

    def __init__(self, initial_command=(0.0, 0.0, 0.0)):
        self._lock = threading.Lock()
        self._cmd = np.clip(np.asarray(initial_command, dtype=np.float64), -self.LIMITS, self.LIMITS)
        self._reset_requested = False
        self._push_requested = False
        self._follow_camera = True

    def on_key(self, keycode):
        with self._lock:
            if keycode in (self.KEY_UP, self.KEY_KP8):
                self._cmd[0] += self.STEPS[0]
            elif keycode in (self.KEY_DOWN, self.KEY_KP2):
                self._cmd[0] -= self.STEPS[0]
            elif keycode in (self.KEY_Z, self.KEY_7, self.KEY_KP7):
                self._cmd[1] += self.STEPS[1]
            elif keycode in (self.KEY_X, self.KEY_8, self.KEY_KP9):
                self._cmd[1] -= self.STEPS[1]
            elif keycode in (self.KEY_LEFT, self.KEY_KP4):
                self._cmd[2] += self.STEPS[2]
            elif keycode in (self.KEY_RIGHT, self.KEY_KP6):
                self._cmd[2] -= self.STEPS[2]
            elif keycode in (self.KEY_ENTER, self.KEY_KP_ENTER, self.KEY_6, self.KEY_KP5):
                self._cmd[:] = 0.0
            elif keycode in (self.KEY_9, self.KEY_END):
                self._push_requested = True
            elif keycode == self.KEY_DELETE:
                self._cmd[:] = 0.0
                self._reset_requested = True
            elif keycode == self.KEY_HOME:
                self._follow_camera = not self._follow_camera
            else:
                return
            self._cmd = np.round(np.clip(self._cmd, -self.LIMITS, self.LIMITS), 2)
            self._cmd[np.abs(self._cmd) < 1e-6] = 0.0

    def snapshot(self):
        with self._lock:
            cmd = self._cmd.copy()
            reset = self._reset_requested
            push = self._push_requested
            follow = self._follow_camera
            self._reset_requested = False
            self._push_requested = False
        return cmd, reset, push, follow

    @staticmethod
    def help_text():
        return (
            "=== AS2W MuJoCo 键盘交互遥控（零冲突键位）===\n"
            "  ↑ / ↓ (或小键盘 8/2)     : 前进 / 后退  vx ±0.2 m/s  (范围 ±1.0)\n"
            "  Z / X (或 7/8, 小键盘 7/9): 左移 / 右移  vy ±0.1 m/s  (范围 ±0.5)\n"
            "  ← / → (或小键盘 4/6)     : 左转 / 右转  wz ±0.2 rad/s(范围 ±0.8)\n"
            "  Enter (或 6, 小键盘 5)   : 一键急停归零 (0, 0, 0)\n"
            "  9 (或 End)               : 一键随机外力推搡 (测试抗摔)\n"
            "  Delete                   : 重置机器人到初始站姿\n"
            "  Home                     : 开关相机自动跟随机器人\n"
            "============================================"
        )


def reset_robot_state(model, data, cfg, qadr):
    mujoco.mj_resetData(model, data)
    root = model.joint("root")
    root_qadr = int(root.qposadr[0])
    data.qpos[root_qadr:root_qadr+3] = cfg.get("initial_base_position", [0, 0, 0.6])
    data.qpos[root_qadr+3:root_qadr+7] = [1, 0, 0, 0]
    data.qpos[qadr] = cfg["default_dof_pos"]
    mujoco.mj_forward(model, data)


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
    if args.seconds is None:
        args.seconds = float("inf") if args.keyboard else 10.0
    if (not math.isinf(args.seconds) and (not math.isfinite(args.seconds) or args.seconds <= 0)) or not np.isfinite(args.command).all():
        parser.error("Duration and commands must be finite; duration must be positive")
    cfg = load_config(args.config)
    runtime = None if args.passive else PolicyRuntime(args.policy, cfg)
    model, data = load_scene(cfg, args.scene)
    qadr = [model.joint(n).qposadr[0] for n in cfg["joint_names"]]
    dadr = [model.joint(n).dofadr[0] for n in cfg["joint_names"]]
    base = model.body(cfg["base_link"]).id
    root_dadr = int(model.joint("root").dofadr[0])
    data.qpos[qadr] = cfg["default_dof_pos"]
    mujoco.mj_forward(model, data)
    max_contacts = 0
    warnings = 0
    q_des, dq_des = np.asarray(cfg["default_dof_pos"]), np.zeros(16)
    active_command = np.asarray(args.command, dtype=np.float64)
    rng = np.random.default_rng()
    def advance(step, cmd):
        nonlocal q_des, dq_des, max_contacts, warnings
        if runtime is not None and step % cfg["decimation"] == 0:
            ang_vel = base_angular_velocity(model, data, base)
            q_des, dq_des = runtime.step(data.qpos[qadr], data.qvel[dadr],
                                        data.xquat[base], ang_vel, cmd)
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
    steps = None if math.isinf(args.seconds) else math.ceil(args.seconds/cfg["dt"])
    completed = 0
    if args.headless:
        for i in range(steps):
            advance(i, active_command)
            completed += 1
    else:
        from mujoco import viewer
        teleop = KeyboardTeleop(args.command) if args.keyboard else None
        if teleop is not None:
            print(teleop.help_text(), flush=True)
        with viewer.launch_passive(model, data, key_callback=teleop.on_key if teleop else None) as window:
            with window.lock():
                window.cam.lookat[:] = [0, 0, 0.3]
                window.cam.distance = 1.8
                window.opt.geomgroup[0] = 0
            deadline = time.monotonic()
            i = 0
            last_hud = 0.0
            while steps is None or i < steps:
                if not window.is_running():
                    break
                follow_camera = False
                if teleop is not None:
                    active_command, do_reset, do_push, follow_camera = teleop.snapshot()
                    if do_reset:
                        reset_robot_state(model, data, cfg, qadr)
                        if runtime is not None:
                            runtime.reset()
                        q_des, dq_des = np.asarray(cfg["default_dof_pos"]), np.zeros(16)
                        i = 0
                        deadline = time.monotonic()
                    if do_push:
                        dvx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.3))
                        dvy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0))
                        dwx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4))
                        dwy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4))
                        data.qvel[root_dadr] += dvx
                        data.qvel[root_dadr+1] += dvy
                        data.qvel[root_dadr+3] += dwx
                        data.qvel[root_dadr+4] += dwy
                        print(
                            f"\n[PUSH] 施加狠踹冲击: dvx={dvx:+.2f}, dvy={dvy:+.2f} m/s | "
                            f"droll={dwx:+.2f}, dpitch={dwy:+.2f} rad/s",
                            flush=True,
                        )
                advance(i, active_command)
                i += 1
                completed += 1
                if follow_camera:
                    with window.lock():
                        window.cam.lookat[0] = data.xpos[base, 0]
                        window.cam.lookat[1] = data.xpos[base, 1]
                window.sync()
                now = time.monotonic()
                if teleop is not None and now - last_hud >= 0.1:
                    vel = base_body_velocity(model, data, base)
                    rot = data.xmat[base].reshape(3, 3)
                    tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1.0, 1.0))))
                    cam_tag = "FOLLOW" if follow_camera else "FREE  "
                    sys.stdout.write(
                        f"\r[TELEOP] CMD=({active_command[0]:+.2f},{active_command[1]:+.2f},{active_command[2]:+.2f}) | "
                        f"REAL=({vel[3]:+.2f},{vel[4]:+.2f},{vel[2]:+.2f}) | z={data.xpos[base,2]:.3f}m | "
                        f"tilt={tilt:4.1f}° | cam={cam_tag}  "
                    )
                    sys.stdout.flush()
                    last_hud = now
                deadline += cfg["dt"]
                time.sleep(max(0, deadline-time.monotonic()))
        if teleop is not None:
            print("", flush=True)
    print(json.dumps({"steps": completed, "simulated_seconds": float(data.time),
                      "max_contacts": max_contacts, "base_z": float(data.xpos[base, 2]),
                      "finite_state": True, "policy": str(args.policy) if args.policy else None,
                      "scene": str(args.scene or cfg["scene"]), "passive": args.passive}))


if __name__ == "__main__":
    main()
