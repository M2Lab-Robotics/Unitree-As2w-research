"""Shared MuJoCo scene, keyboard controls and simulation loop for AS2W policies."""
import json
import math
from pathlib import Path
import sys
import threading
import time

import mujoco
import numpy as np
from deploy.common.config import ROOT
from deploy.common.runtime import pd_torque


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


class StanceDiagnostics:
    """Sample AS2W geometry at control boundaries in a finite, headless trial."""

    def __init__(self, model, data, base):
        self.base = base
        legs = ("FR", "FL", "RR", "RL")
        self.model = model
        self.root = int(model.joint("root").dofadr[0])
        self.first_box = None
        self.contact_mu = set()
        self.hips = [model.joint(leg + "_hip").qposadr[0] for leg in legs]
        self.feet = [model.body(leg + "_foot").id for leg in legs]
        self.wheels = []
        for body in self.feet:
            # The wheel cylinder is laterally offset from the foot body origin.
            ids = np.flatnonzero((model.geom_bodyid == body) &
                                 (model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER))
            if len(ids) != 1:
                raise ValueError("Expected one wheel cylinder per foot")
            self.wheels.append(ids[0])
        self.samples = []
        self.events = {"initial": 0}
        self.sample(data)

    def sample(self, data):
        def spans(points):
            return np.linalg.norm(points[::2] - points[1::2], axis=1)

        # Project the wheel axle onto the contact plane. Include wheel rotation
        # in the velocity of the material point touching static terrain.
        model = self.model
        slip = []
        jac = np.empty((3, model.nv))
        for contact in data.contact:
            g, terrain = contact.geom
            if terrain in self.wheels:
                g, terrain = terrain, g
            if g not in self.wheels or model.geom_bodyid[terrain] != 0 or contact.efc_address < 0:
                continue
            self.contact_mu.add(float(contact.friction[0]))
            if (self.first_box is None and g in self.wheels[:2]
                    and model.geom_type[terrain] == mujoco.mjtGeom.mjGEOM_BOX):
                self.first_box = len(self.samples)
            normal = contact.frame[:3]
            axle = data.geom_xmat[g].reshape(3, 3)[:, 2]
            lateral = axle - normal * (normal @ axle)
            length = np.linalg.norm(lateral)
            if length > 1e-6:
                mujoco.mj_jac(model, data, jac, None, contact.pos, model.geom_bodyid[g])
                slip.append(abs(lateral @ jac @ data.qvel) / length)
        vel = base_body_velocity(model, data, self.base)
        tilt = math.degrees(math.acos(float(np.clip(data.xmat[self.base, 8], -1, 1))))
        self.samples.append([data.time, *data.xpos[self.base], *spans(data.geom_xpos[self.wheels]),
                             *spans(data.xpos[self.feet]), *data.qpos[self.hips],
                             *data.qvel[self.root:self.root + 2], vel[2], vel[1], tilt,
                             np.mean(slip) if slip else np.nan])

    def report(self):
        frames = np.asarray(self.samples)
        result = {"initial_base_z_m": frames[0, 3], "initial_wheel_span_m": frames[0, 4:6].tolist(),
                  "initial_foot_span_m": frames[0, 6:8].tolist(), "hip_order": ["FR", "FL", "RR", "RL"]}

        result["wheel_contact_mu"] = sorted(self.contact_mu)
        if self.first_box is not None:
            start = self.first_box
            end = np.searchsorted(frames[:, 0], frames[start, 0] + 1.0 - 1e-9, side="left")
            entry = frames[start:end]
            result["front_wheel_box_contact"] = {
                "time_s": entry[0, 0], "samples_first_1s": len(entry),
                "min_world_vx_m_s": entry[:, 12].min(),
                "peak_abs_pitch_rate_rad_s": np.abs(entry[:, 15]).max(),
                "peak_tilt_deg": entry[:, 16].max(),
            }

        def window(rows):
            slip = rows[:, 17]
            slip = slip[np.isfinite(slip)]
            return {
                "mean_speed_xy_m_s": np.linalg.norm(rows[:, 12:14], axis=1).mean(),
                "mean_abs_yaw_rate_rad_s": np.abs(rows[:, 14]).mean(),
                "mean_abs_lateral_slip_m_s": slip.mean() if slip.size else None,
                "duration_s": rows[-1, 0] - rows[0, 0],
                "drift_xy_m": np.linalg.norm(rows[-1, 1:3] - rows[0, 1:3]),
                "base_z_mean_m": rows[:, 3].mean(),
                "wheel_span_mean_m": rows[:, 4:6].mean(0).tolist(),
                "wheel_span_ptp_m": np.ptp(rows[:, 4:6], axis=0).tolist(),
                "foot_span_mean_m": rows[:, 6:8].mean(0).tolist(),
                "foot_span_ptp_m": np.ptp(rows[:, 6:8], axis=0).tolist(),
                "hip_mean_rad": rows[:, 8:12].mean(0).tolist(),
                "hip_ptp_rad": np.ptp(rows[:, 8:12], axis=0).tolist(),
            }

        # Adjacent intervals share the boundary pose immediately before the intervention.
        ends = [*self.events.values(), len(frames) - 1]
        for (name, start), end in zip(self.events.items(), ends[1:]):
            rows = frames[start:end + 1]
            split = np.searchsorted(rows[:, 0], rows[0, 0] + 2.0 - 1e-9)
            result[name] = {"start_s": rows[0, 0], "whole": window(rows),
                            "first_2s": window(rows[:split + 1]),
                            "steady": window(rows[split:]) if split + 1 < len(rows) else None}
        return result


def run_simulation(cfg, runtime, *, scene, policy, command, headless, keyboard, seconds,
                   diagnostics=False, noslip_iterations=None, initial_height=None, stop_at=None, push_at=None, friction=None,
                   observer=None, initial_yaw=0.0):
    """Run MuJoCo in the joint order declared by the selected policy."""
    if (diagnostics or stop_at is not None or push_at is not None) and (not headless or not math.isfinite(seconds)):
        raise ValueError("Diagnostics require a finite headless trial")
    if initial_height is not None:
        position = list(cfg.get("initial_base_position", [0, 0, 0.6]))
        position[2] = initial_height
        cfg = dict(cfg, initial_base_position=position)
    model, data = load_scene(cfg, scene)
    if runtime is not None and hasattr(runtime, "bind_mujoco"):
        runtime.bind_mujoco(model, data)
    if initial_yaw:
        adr = int(model.joint("root").qposadr[0])
        data.qpos[adr+3:adr+7] = [math.cos(initial_yaw/2), 0, 0, math.sin(initial_yaw/2)]
        mujoco.mj_forward(model, data)
    if friction is not None:
        if not math.isfinite(friction) or friction <= 0:
            raise ValueError("Sliding friction must be finite and positive")
        # Equal-priority geoms mix by maximum. Set both sides for this trial.
        model.geom_friction[:, 0] = friction
        mujoco.mj_forward(model, data)
    if noslip_iterations is not None:
        model.opt.noslip_iterations = noslip_iterations
    max_tilt = 0.0
    qadr = [model.joint(n).qposadr[0] for n in cfg["joint_names"]]
    dadr = [model.joint(n).dofadr[0] for n in cfg["joint_names"]]
    base = model.body(cfg["base_link"]).id
    initial_xy = data.xpos[base, :2].copy()
    root_dadr = int(model.joint("root").dofadr[0])
    max_contacts = 0
    q_des, dq_des = np.asarray(cfg["default_dof_pos"]), np.zeros(16)
    active_command = np.array(command, dtype=np.float64)
    stance = StanceDiagnostics(model, data, base) if diagnostics else None
    rng = np.random.default_rng()

    def advance(step, cmd):
        nonlocal q_des, dq_des, max_contacts, max_tilt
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
        tilt = math.acos(float(np.clip(data.xmat[base, 8], -1, 1)))
        max_tilt = max(max_tilt, math.degrees(tilt))

    steps = None if math.isinf(seconds) else math.ceil(seconds/cfg["dt"])
    completed = 0
    if headless:
        events = {}
        for name, when in (("stop", stop_at), ("push", push_at)):
            if when is not None:
                if not 0 < when < seconds:
                    raise ValueError("Events must be strictly inside the trial")
                tick = round(when / cfg["control_dt"])
                if not math.isclose(tick * cfg["control_dt"], when):
                    raise ValueError("Events must be on control boundaries inside the trial")
                step = tick * cfg["decimation"]
                if step in events:
                    raise ValueError("Stop and push must be on separate control ticks")
                events[step] = name
        for i in range(steps):
            if i in events:
                event = events[i]
                if event == "stop":
                    active_command.fill(0)
                elif event == "push":
                    data.qvel[root_dadr + 1] += 0.3
                    mujoco.mj_forward(model, data)
                if stance:
                    stance.events[event] = len(stance.samples) - 1
            advance(i, active_command)
            if observer is not None and (i + 1) % cfg["decimation"] == 0:
                observer(model, data, base, dq_des)
            completed += 1
            if stance and (completed % cfg["decimation"] == 0 or completed == steps):
                stance.sample(data)
    else:
        from mujoco import viewer
        teleop = KeyboardTeleop(command) if keyboard else None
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
                        max_tilt = 0.0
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
    extra = {}
    if stance:
        extra["diagnostics"] = {"noslip_iterations": model.opt.noslip_iterations, **stance.report()}
    print(json.dumps({**extra, "steps": completed, "simulated_seconds": float(data.time),
                      "max_contacts": max_contacts, "base_z": float(data.xpos[base, 2]),
                      "displacement_xy_m": (data.xpos[base, :2] - initial_xy).tolist(),
                      "max_tilt_deg": max_tilt, "base_z_m": float(data.xpos[base, 2]),
                      "finite_state": True, "policy": str(policy) if policy else None,
                      "scene": str(scene or cfg["scene"]), "passive": runtime is None}))
