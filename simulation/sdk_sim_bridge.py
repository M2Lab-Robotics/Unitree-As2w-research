"""MuJoCo <-> Unitree unitree_hg DDS simulation bridge (virtual AS2W robot).

Runs a 500 Hz MuJoCo physics server that speaks real CycloneDDS (`rt/lowstate`
and `rt/lowcmd`) on local loopback (`lo`, non-zero DDS domain) so `deploy/python/sim_to_real.py`
can be validated end-to-end across two separate OS processes before touching hardware.
"""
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
import yaml

from deploy.common.remote_controller import KeyMap, pack_wireless_remote, velocity_to_sticks
from deploy.common.config import DEFAULT_CONFIG, ROOT, load_config, validate_hardware
from simulation.runner import base_angular_velocity, base_body_velocity, load_scene, reset_robot_state


def policy_to_hardware_state(q_policy, dq_policy, hw):
    """Inverse of sim_to_real's q_policy = sign * (q_hw - offset)."""
    signs = np.asarray(hw["motor_signs"], dtype=np.float64)
    offsets = np.asarray(hw["position_offsets"], dtype=np.float64)
    q_hw = signs * np.asarray(q_policy, dtype=np.float64) + offsets
    dq_hw = signs * np.asarray(dq_policy, dtype=np.float64)
    return q_hw, dq_hw


def hardware_cmd_to_policy_torque(motor_cmds, q_policy, dq_policy, hw, torque_limits):
    """Decode unitree_hg MotorCmd_ (tau + kp*(q-q_hw) + kd*(dq-dq_hw)) into MuJoCo joint torque."""
    indices = hw["motor_indices"]
    signs = np.asarray(hw["motor_signs"], dtype=np.float64)
    q_hw, dq_hw = policy_to_hardware_state(q_policy, dq_policy, hw)
    tau_policy = np.zeros(16, dtype=np.float64)
    is_damping_only = True
    has_active_motor = False
    for j, idx in enumerate(indices):
        cmd = motor_cmds[idx]
        if int(cmd.mode) == 0:
            continue
        has_active_motor = True
        tau_hw = (
            float(cmd.tau)
            + float(cmd.kp) * (float(cmd.q) - q_hw[j])
            + float(cmd.kd) * (float(cmd.dq) - dq_hw[j])
        )
        tau_policy[j] = signs[j] * tau_hw
        if abs(float(cmd.tau)) > 1e-6 or abs(float(cmd.kp)) > 1e-6 or abs(float(cmd.kd)) <= 1e-6:
            is_damping_only = False
    limits = np.asarray(torque_limits, dtype=np.float64)
    return np.clip(tau_policy, -limits, limits), (has_active_motor and is_damping_only)


class VirtualRemoteTeleop:
    """Thread-safe conflict-free keyboard virtual Unitree remote for MuJoCo DDS bridge."""

    LIMITS = np.array([1.0, 0.5, math.pi / 4], dtype=np.float64)
    STEPS = np.array([0.2, 0.1, 0.2], dtype=np.float64)

    # Conflict-free GLFW keycodes (avoids MuJoCo viewer built-in letter/Space/Backspace/0-5/F1-F5 shortcuts)
    KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
    KEY_KP8, KEY_KP2, KEY_KP4, KEY_KP6, KEY_KP7, KEY_KP9, KEY_KP5 = 328, 322, 324, 326, 327, 329, 325
    KEY_Z, KEY_X = 90, 88
    KEY_6, KEY_7, KEY_8, KEY_9 = 54, 55, 56, 57
    KEY_ENTER, KEY_KP_ENTER = 257, 335
    KEY_DELETE, KEY_HOME, KEY_END = 261, 268, 269
    KEY_F6, KEY_F7, KEY_F8, KEY_F9 = 295, 296, 297, 298
    KEY_COMMA, KEY_PERIOD, KEY_SLASH, KEY_APOSTROPHE = 44, 46, 47, 39

    def __init__(self, initial_command=(0.0, 0.0, 0.0), gantry=False, button_hold_seconds=0.30):
        self._lock = threading.Lock()
        self._cmd = np.clip(np.asarray(initial_command, dtype=np.float64), -self.LIMITS, self.LIMITS)
        self._reset_requested = False
        self._push_requested = False
        self._follow_camera = True
        self._gantry = bool(gantry)
        self._button_hold = float(button_hold_seconds)
        self._button_until = {}

    def on_key(self, keycode):
        now = time.monotonic()
        with self._lock:
            if keycode in (self.KEY_F6, self.KEY_COMMA):
                self._button_until[KeyMap.start] = now + self._button_hold
                print("\n[REMOTE] 发送虚拟按键: Start (开始腿部姿态插值)", flush=True)
                return
            if keycode in (self.KEY_F7, self.KEY_PERIOD):
                self._button_until[KeyMap.A] = now + self._button_hold
                print("\n[REMOTE] 发送虚拟按键: A (启用 RL 策略)", flush=True)
                return
            if keycode in (self.KEY_F8, self.KEY_SLASH):
                self._button_until[KeyMap.select] = now + self._button_hold
                self._cmd[:] = 0.0
                print("\n[REMOTE] 发送虚拟按键: Select (安全阻尼急停)", flush=True)
                return
            if keycode in (self.KEY_F9, self.KEY_APOSTROPHE):
                self._gantry = not self._gantry
                print(f"\n[BRIDGE] 虚拟龙门架吊装保护: {'ON (悬空)' if self._gantry else 'OFF (落地)'}", flush=True)
                return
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
            self._cmd = np.round(np.clip(self._cmd, -self.LIMITS, self.LIMITS), 3)
            self._cmd[np.abs(self._cmd) < 1e-6] = 0.0

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            cmd = self._cmd.copy()
            reset = self._reset_requested
            push = self._push_requested
            follow = self._follow_camera
            gantry = self._gantry
            self._reset_requested = False
            self._push_requested = False
            buttons = [k for k, until in list(self._button_until.items()) if until > now]
            for k in list(self._button_until.keys()):
                if self._button_until[k] <= now:
                    del self._button_until[k]
        return cmd, buttons, reset, push, follow, gantry

    @staticmethod
    def help_text():
        return (
            "=== AS2W MuJoCo <-> Unitree DDS 虚拟机器人仿真桥（零冲突键位）===\n"
            "  , (逗号) 或 F6           : 虚拟遥控器 [Start]  (开始腿部姿态插值)\n"
            "  . (句号) 或 F7           : 虚拟遥控器 [A]      (插值完成后启用 RL 策略)\n"
            "  / (斜杠) 或 F8           : 虚拟遥控器 [Select] (触发安全阻尼急停并退出控制器)\n"
            "  ' (引号) 或 F9           : 开关虚拟龙门架吊装保护 (悬空 / 落地)\n"
            "  ↑ / ↓ (或小键盘 8/2)     : 虚拟左摇杆 前进/后退 vx ±0.2 m/s (范围 ±1.0)\n"
            "  Z / X (或 7/8, 小键盘 7/9): 虚拟左摇杆 左移/右移 vy ±0.1 m/s (范围 ±0.5)\n"
            "  ← / → (或小键盘 4/6)     : 虚拟右摇杆 左转/右转 wz ±0.2 rad/s (范围 ±0.785)\n"
            "  Enter (或 6, 小键盘 5)   : 虚拟摇杆一键回中归零 (0, 0, 0)\n"
            "  9 (或 End)               : 一键随机外力推搡 (测试 DDS 闭环抗摔)\n"
            "  Delete                   : 重置虚拟机器人到初始站姿\n"
            "  Home                     : 开关相机自动跟随机器人\n"
            "================================================================="
        )


def scripted_remote_state(elapsed_since_cmd, settle_seconds, total_run_seconds):
    """Deterministic virtual remote timeline for headless end-to-end DDS closed-loop tests."""
    if elapsed_since_cmd is None:
        return (0.0, 0.0, 0.0), []
    t = elapsed_since_cmd
    t_start = 0.25
    t_a = t_start + settle_seconds + 0.35
    t_select = max(t_a + 1.0, total_run_seconds - 0.6)
    buttons = []
    if t_start <= t < t_start + 0.25:
        buttons.append(KeyMap.start)
    if t_a <= t < t_a + 0.25:
        buttons.append(KeyMap.A)
    if t_select <= t < t_select + 0.30:
        buttons.append(KeyMap.select)
    if t < t_a + 0.8:
        cmd = (0.0, 0.0, 0.0)
    elif t < t_a + 2.6:
        cmd = (0.8, 0.0, 0.0)
    elif t < t_a + 4.2:
        cmd = (0.0, 0.3, 0.0)
    elif t < t_a + 5.8:
        cmd = (0.0, 0.0, 0.5)
    else:
        cmd = (0.0, 0.0, 0.0)
    return cmd, buttons


def apply_virtual_gantry(model, data, base_id, root_dadr, target_z=0.58):
    """Soft vertical + attitude hoist on base_link to emulate a lab test gantry."""
    z = float(data.xpos[base_id, 2])
    vz = float(data.qvel[root_dadr + 2])
    fz = 2500.0 * (target_z - z) - 250.0 * vz
    rot = data.xmat[base_id].reshape(3, 3)
    # Restore body Z toward world Z using small-angle cross product in world frame
    tilt_axis = np.cross(rot[:, 2], np.array([0.0, 0.0, 1.0]))
    ang_vel_world = data.qvel[root_dadr + 3 : root_dadr + 6]
    torque_world = 180.0 * tilt_axis - 25.0 * ang_vel_world
    data.xfrc_applied[base_id, 0] = -40.0 * float(data.qvel[root_dadr])
    data.xfrc_applied[base_id, 1] = -40.0 * float(data.qvel[root_dadr + 1])
    data.xfrc_applied[base_id, 2] = max(0.0, fz)
    data.xfrc_applied[base_id, 3:6] = torque_world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware", type=Path, default=ROOT / "deploy/configs/hardware.sim.yaml")
    parser.add_argument("--scene", type=Path, help="Override MuJoCo scene XML")
    parser.add_argument("--interface", default="lo", help="Loopback interface only (default: lo)")
    parser.add_argument("--domain-id", type=int, default=1, help="Non-zero DDS domain id (default: 1)")
    parser.add_argument("--headless", action="store_true", help="Run without 3D viewer")
    parser.add_argument("--seconds", type=float, default=None, help="Wall/sim duration (default: inf in viewer, 12s headless)")
    parser.add_argument("--auto-sequence", action="store_true",
                        help="Headless scripted remote sequence: Start -> settle -> A -> omni drive -> Select")
    parser.add_argument("--gantry", action="store_true", help="Start with virtual gantry hoist enabled (toggle via ' or F9)")
    parser.add_argument("--no-standby-hold", action="store_true",
                        help="Do not hold default_dof_pos before LowCmd arrives")
    args = parser.parse_args()

    if args.interface != "lo":
        parser.error("sdk_sim_bridge.py is restricted to --interface lo to stay isolated from physical robots")
    if args.domain_id <= 0:
        parser.error("sdk_sim_bridge.py requires a positive non-zero --domain-id (default 1)")
    if args.seconds is None:
        args.seconds = 12.0 if args.headless else float("inf")
    if not math.isinf(args.seconds) and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive")

    cfg = load_config(args.config)
    hw = yaml.safe_load(args.hardware.read_text())
    validate_hardware(hw)
    if hw.get("sim_only") is not True:
        raise ValueError("sdk_sim_bridge.py requires a hardware config explicitly marked sim_only: true")
    torque_limits = np.asarray(hw["torque_limits"], dtype=np.float64)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    model, data = load_scene(cfg, args.scene)
    qadr = [model.joint(n).qposadr[0] for n in cfg["joint_names"]]
    dadr = [model.joint(n).dofadr[0] for n in cfg["joint_names"]]
    base = model.body(cfg["base_link"]).id
    root_dadr = int(model.joint("root").dofadr[0])
    default_q = np.asarray(cfg["default_dof_pos"], dtype=np.float64)

    ChannelFactoryInitialize(args.domain_id, args.interface)
    crc = CRC()
    state_pub = ChannelPublisher(hw["state_topic"], LowState_)
    state_pub.Init()

    cmd_lock = threading.Lock()
    latest_cmd = None
    latest_cmd_time = None
    first_cmd_time = None
    rx_cmds = 0
    crc_errors = 0

    def on_lowcmd(msg):
        nonlocal latest_cmd, latest_cmd_time, first_cmd_time, rx_cmds, crc_errors
        if crc.Crc(msg) != msg.crc:
            with cmd_lock:
                crc_errors += 1
            return
        now_rx = time.monotonic()
        with cmd_lock:
            latest_cmd = msg
            latest_cmd_time = now_rx
            if first_cmd_time is None:
                first_cmd_time = now_rx
            rx_cmds += 1

    cmd_sub = ChannelSubscriber(hw["command_topic"], LowCmd_)
    cmd_sub.Init(on_lowcmd, 10)

    state_msg = unitree_hg_msg_dds__LowState_()
    state_msg.mode_pr = hw["mode_pr"]
    state_msg.mode_machine = hw["mode_machine"]
    indices = hw["motor_indices"]
    motor_modes = hw["motor_modes"]
    signs = np.asarray(hw["motor_signs"], dtype=np.float64)

    tick = 0
    tx_states = 0
    last_applied_tau = np.zeros(16, dtype=np.float64)
    damping_hold_until = 0.0
    last_damping_cmd = None
    cmd_timeout = float(hw["state_timeout"])

    def publish_state(remote_cmd, active_buttons):
        nonlocal tick, tx_states
        tick = (tick + 1) & 0xFFFFFFFF
        q_policy = data.qpos[qadr]
        dq_policy = data.qvel[dadr]
        q_hw, dq_hw = policy_to_hardware_state(q_policy, dq_policy, hw)
        ang_vel = base_angular_velocity(model, data, base)
        quat = data.xquat[base]

        state_msg.tick = tick
        state_msg.mode_pr = hw["mode_pr"]
        state_msg.mode_machine = hw["mode_machine"]
        for k in range(4):
            state_msg.imu_state.quaternion[k] = float(quat[k])
        for k in range(3):
            state_msg.imu_state.gyroscope[k] = float(ang_vel[k])
        for j, idx in enumerate(indices):
            ms = state_msg.motor_state[idx]
            ms.mode = int(motor_modes[j])
            ms.q = float(q_hw[j])
            ms.dq = float(dq_hw[j])
            ms.tau_est = float(signs[j] * last_applied_tau[j])

        lx, ly, rx, ry = velocity_to_sticks(remote_cmd)
        state_msg.wireless_remote = pack_wireless_remote(active_buttons, lx=lx, ly=ly, rx=rx, ry=ry)
        state_msg.crc = crc.Crc(state_msg)
        state_pub.Write(state_msg)
        tx_states += 1

    def step_physics(now_mono, gantry_enabled):
        nonlocal last_applied_tau, damping_hold_until, last_damping_cmd
        with cmd_lock:
            cmd = latest_cmd
            cmd_t = latest_cmd_time
        q_policy = data.qpos[qadr]
        dq_policy = data.qvel[dadr]

        mode_tag = "STANDBY "
        if cmd is not None and cmd_t is not None and (now_mono - cmd_t) <= cmd_timeout:
            tau, is_damp = hardware_cmd_to_policy_torque(cmd.motor_cmd, q_policy, dq_policy, hw, torque_limits)
            if is_damp:
                last_damping_cmd = cmd
                damping_hold_until = now_mono + 1.0
                mode_tag = "DDS-DAMP"
            else:
                mode_tag = "DDS-CMD "
        elif last_damping_cmd is not None and now_mono <= damping_hold_until:
            tau, _ = hardware_cmd_to_policy_torque(last_damping_cmd.motor_cmd, q_policy, dq_policy, hw, torque_limits)
            mode_tag = "DDS-DAMP"
        elif args.no_standby_hold:
            tau = np.zeros(16, dtype=np.float64)
            mode_tag = "FREE    "
        else:
            # Emulate robot standby standing hold (firm legs + braked wheels) until LowCmd arrives.
            standby_kp = np.array([80.0] * 12 + [0.0] * 4, dtype=np.float64)
            standby_kd = np.array([3.0] * 12 + [5.0] * 4, dtype=np.float64)
            tau = np.clip(standby_kp * (default_q - q_policy) - standby_kd * dq_policy,
                          -torque_limits, torque_limits)
            mode_tag = "STANDBY "

        last_applied_tau = tau
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dadr] = tau
        data.xfrc_applied[:] = 0.0
        if gantry_enabled:
            apply_virtual_gantry(model, data, base, root_dadr)

        old_time = data.time
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if data.time <= old_time or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError("MuJoCo diverged or reset")
        if sum(w.number for w in data.warning):
            raise RuntimeError("MuJoCo emitted a numerical warning")
        return mode_tag

    print(
        f"[BRIDGE] Listening on DDS domain={args.domain_id} iface={args.interface} "
        f"pub={hw['state_topic']} sub={hw['command_topic']} (500 Hz)",
        flush=True,
    )

    rng = np.random.default_rng()
    completed = 0
    max_tilt_deg = 0.0
    min_base_z = float("inf")
    policy_phase_max_tilt_deg = 0.0
    policy_phase_min_z = float("inf")
    vel_samples = {"fwd": [], "lat": [], "yaw": []}
    started = deadline = time.monotonic()

    try:
        if args.headless:
            while time.monotonic() - started < args.seconds:
                now = time.monotonic()
                with cmd_lock:
                    t_first = first_cmd_time
                elapsed_cmd = None if t_first is None else (now - t_first)
                if args.auto_sequence:
                    rem_cmd, buttons = scripted_remote_state(elapsed_cmd, hw["settle_seconds"], args.seconds)
                else:
                    rem_cmd, buttons = (0.0, 0.0, 0.0), []
                publish_state(rem_cmd, buttons)
                step_physics(now, args.gantry)
                completed += 1
                rot = data.xmat[base].reshape(3, 3)
                tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1.0, 1.0))))
                z = float(data.xpos[base, 2])
                if completed > 250:  # ignore initial 0.5s drop settle
                    max_tilt_deg = max(max_tilt_deg, tilt)
                    min_base_z = min(min_base_z, z)
                if args.auto_sequence and elapsed_cmd is not None:
                    vel = base_body_velocity(model, data, base)
                    t_a = 0.25 + hw["settle_seconds"] + 0.35
                    t_select = max(t_a + 1.0, args.seconds - 0.6)
                    if t_a + 0.5 <= elapsed_cmd < t_select:
                        policy_phase_max_tilt_deg = max(policy_phase_max_tilt_deg, tilt)
                        policy_phase_min_z = min(policy_phase_min_z, z)
                    if t_a + 1.4 <= elapsed_cmd < t_a + 2.5:
                        vel_samples["fwd"].append(float(vel[3]))
                    elif t_a + 3.2 <= elapsed_cmd < t_a + 4.1:
                        vel_samples["lat"].append(float(vel[4]))
                    elif t_a + 4.8 <= elapsed_cmd < t_a + 5.7:
                        vel_samples["yaw"].append(float(vel[2]))
                deadline += cfg["dt"]
                time.sleep(max(0.0, deadline - time.monotonic()))
        else:
            from mujoco import viewer

            teleop = VirtualRemoteTeleop(gantry=args.gantry)
            print(teleop.help_text(), flush=True)
            with viewer.launch_passive(model, data, key_callback=teleop.on_key) as window:
                with window.lock():
                    window.cam.lookat[:] = [0, 0, 0.3]
                    window.cam.distance = 1.8
                    window.opt.geomgroup[0] = 0
                deadline = time.monotonic()
                last_hud = 0.0
                while math.isinf(args.seconds) or (time.monotonic() - started < args.seconds):
                    if not window.is_running():
                        break
                    now = time.monotonic()
                    rem_cmd, buttons, do_reset, do_push, follow_cam, gantry_on = teleop.snapshot(now)
                    if do_reset:
                        reset_robot_state(model, data, cfg, qadr)
                        last_applied_tau = np.zeros(16, dtype=np.float64)
                        deadline = time.monotonic()
                    if do_push:
                        dvx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.3))
                        dvy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0))
                        dwx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4))
                        dwy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4))
                        data.qvel[root_dadr] += dvx
                        data.qvel[root_dadr + 1] += dvy
                        data.qvel[root_dadr + 3] += dwx
                        data.qvel[root_dadr + 4] += dwy
                        print(
                            f"\n[PUSH] 施加狠踹冲击: dvx={dvx:+.2f}, dvy={dvy:+.2f} m/s | "
                            f"droll={dwx:+.2f}, dpitch={dwy:+.2f} rad/s",
                            flush=True,
                        )
                    publish_state(rem_cmd, buttons)
                    mode_tag = step_physics(now, gantry_on)
                    completed += 1
                    rot = data.xmat[base].reshape(3, 3)
                    tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1.0, 1.0))))
                    z = float(data.xpos[base, 2])
                    if completed > 250:
                        max_tilt_deg = max(max_tilt_deg, tilt)
                        min_base_z = min(min_base_z, z)
                    if follow_cam:
                        with window.lock():
                            window.cam.lookat[0] = data.xpos[base, 0]
                            window.cam.lookat[1] = data.xpos[base, 1]
                    window.sync()
                    if now - last_hud >= 0.1:
                        vel = base_body_velocity(model, data, base)
                        gantry_tag = "GANTRY" if gantry_on else "GROUND"
                        sys.stdout.write(
                            f"\r[{mode_tag}|{gantry_tag}] RX={rx_cmds:5d} | "
                            f"CMD=({rem_cmd[0]:+.2f},{rem_cmd[1]:+.2f},{rem_cmd[2]:+.2f}) | "
                            f"REAL=({vel[3]:+.2f},{vel[4]:+.2f},{vel[2]:+.2f}) | "
                            f"z={z:.3f}m | tilt={tilt:4.1f}°  "
                        )
                        sys.stdout.flush()
                        last_hud = now
                    deadline += cfg["dt"]
                    time.sleep(max(0.0, deadline - time.monotonic()))
            print("", flush=True)
    finally:
        cmd_sub.Close()
        state_pub.Close()

    summary = {
        "steps": completed,
        "tx_states": tx_states,
        "rx_cmds": rx_cmds,
        "crc_errors": crc_errors,
        "max_tilt_deg": round(max_tilt_deg, 2),
        "min_base_z": round(min_base_z, 4) if math.isfinite(min_base_z) else None,
        "policy_phase_max_tilt_deg": round(policy_phase_max_tilt_deg, 2) if policy_phase_max_tilt_deg > 0 else None,
        "policy_phase_min_z": round(policy_phase_min_z, 4) if math.isfinite(policy_phase_min_z) else None,
        "final_base_z": round(float(data.xpos[base, 2]), 4),
        "mean_fwd_vx": round(float(np.mean(vel_samples["fwd"])), 3) if vel_samples["fwd"] else None,
        "mean_lat_vy": round(float(np.mean(vel_samples["lat"])), 3) if vel_samples["lat"] else None,
        "mean_yaw_wz": round(float(np.mean(vel_samples["yaw"])), 3) if vel_samples["yaw"] else None,
        "finite_state": True,
    }
    print("[BRIDGE_SUMMARY] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
