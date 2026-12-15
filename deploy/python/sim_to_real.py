"""Python SDK deployment adapter, adapted from LocoWheeledLegged.

Default is shadow inference (no command publisher). --execute additionally needs
verified AS2W hardware parameters and a released manufacturer controller.
Use --sim-bridge (locked to loopback + non-zero DDS domain + sim_only hardware config)
to test the exact same DDS communication and state machine against simulation/sdk_sim_bridge.py.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import yaml
from deploy.common.config import ROOT, DEFAULT_CONFIG, load_config, validate_hardware
from deploy.common.runtime import PolicyRuntime, pd_torque, remote_velocity_command


def pack_motor_commands(motor_cmds, cfg, hw, q, dq, q_des, dq_des, torque_limits, *,
                        active, control_mode="pd"):
    """Populate motor_cmds in motor-side PD mode (q/dq/kp/kd, tau=0) or host-side tau mode."""
    indices = hw["motor_indices"]
    signs = np.asarray(hw["motor_signs"], dtype=float)
    offsets = np.asarray(hw["position_offsets"], dtype=float)
    modes = hw["motor_modes"]

    if not active:
        for j, i in enumerate(indices):
            cmd = motor_cmds[i]
            cmd.mode = modes[j]
            cmd.q = 0.0
            cmd.dq = 0.0
            cmd.kp = 0.0
            cmd.kd = 0.0
            cmd.tau = 0.0
        return

    if control_mode == "pd":
        q_des_arr = np.asarray(q_des, dtype=float)
        dq_des_arr = np.asarray(dq_des, dtype=float)
        if not np.isfinite(q_des_arr).all() or not np.isfinite(dq_des_arr).all():
            raise ValueError("Non-finite motor target")
        wheel_set = set(cfg["wheel_indices"])
        rl_kp = np.asarray(cfg["rl_kp"], dtype=float)
        rl_kd = np.asarray(cfg["rl_kd"], dtype=float)
        for j, i in enumerate(indices):
            cmd = motor_cmds[i]
            cmd.mode = modes[j]
            cmd.tau = 0.0
            cmd.kp = float(rl_kp[j])
            cmd.kd = float(rl_kd[j])
            if j in wheel_set:
                cmd.q = 0.0
                cmd.dq = float(signs[j] * dq_des_arr[j])
            else:
                cmd.q = float(signs[j] * q_des_arr[j] + offsets[j])
                cmd.dq = float(signs[j] * dq_des_arr[j])
        return

    if control_mode == "tau":
        torque = np.clip(pd_torque(cfg, q, dq, q_des, dq_des), -torque_limits, torque_limits)
        for j, i in enumerate(indices):
            cmd = motor_cmds[i]
            cmd.mode = modes[j]
            cmd.q = 0.0
            cmd.dq = 0.0
            cmd.kp = 0.0
            cmd.kd = 0.0
            cmd.tau = float(signs[j] * torque[j])
        return

    raise ValueError(f"Unsupported control_mode: {control_mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware", type=Path, default=ROOT / "deploy/configs/hardware.example.yaml")
    parser.add_argument("--interface", required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--execute", action="store_true", help="Publish only after verified hardware setup")
    parser.add_argument("--control-mode", choices=("pd", "tau"), default="pd",
                        help="Motor-side PD (q/dq/kp/kd, tau=0, default) or host-side clipped torque (tau, kp=kd=0)")
    parser.add_argument("--command-source", choices=("zero", "remote"), default="zero",
                        help="Zero velocity or bounded robot remote-controller velocity")
    parser.add_argument("--sim-bridge", action="store_true",
                        help="Local MuJoCo DDS simulation bridge only (requires --interface lo, non-zero domain, sim_only config)")
    parser.add_argument("--domain-id", type=int, default=None,
                        help="DDS domain id (0 on physical robot; defaults to 1 and must be >0 with --sim-bridge)")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Select a physical robot interface and a finite positive duration")
    if args.sim_bridge:
        if args.interface != "lo":
            parser.error("--sim-bridge requires --interface lo to stay isolated from physical robots")
        domain_id = 1 if args.domain_id is None else args.domain_id
        if domain_id <= 0:
            parser.error("--sim-bridge requires a positive non-zero --domain-id")
    else:
        if args.interface == "lo":
            parser.error("Select a physical robot interface and a finite positive duration")
        if args.domain_id is not None and args.domain_id != 0:
            parser.error("--domain-id is only configurable with --sim-bridge")
        domain_id = 0
    cfg = load_config(args.config)
    hw = yaml.safe_load(args.hardware.read_text())
    validate_hardware(hw)  # Runs before importing SDK or opening any communication.
    is_sim_hw = bool(hw.get("sim_only", False))
    if args.sim_bridge and not is_sim_hw:
        raise ValueError("--sim-bridge requires a hardware config explicitly marked sim_only: true")
    if not args.sim_bridge and is_sim_hw:
        raise ValueError("Refusing to use a sim_only hardware config without --sim-bridge")
    if hw.get("imu_frame") != "base_link":
        raise ValueError("IMU must be verified in the base_link frame with wxyz quaternion")
    torque_limits = np.asarray(hw.get("torque_limits", []), dtype=float)
    if torque_limits.shape != (16,) or not np.isfinite(torque_limits).all() or np.any(torque_limits <= 0):
        raise ValueError("Supply 16 verified hardware torque limits")
    if np.any(torque_limits > cfg["torque_limits"]):
        raise ValueError("Hardware limits exceed the model contract")
    runtime = PolicyRuntime(args.policy, cfg)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    from deploy.common.remote_controller import RemoteController, KeyMap

    indices = hw["motor_indices"]
    signs = np.asarray(hw["motor_signs"])
    offsets = np.asarray(hw["position_offsets"])
    ChannelFactoryInitialize(domain_id, args.interface)
    publisher = None
    latest = None
    rx_ticks = 0
    def receive(msg):
        nonlocal latest, rx_ticks
        if latest is None or msg.tick != latest[0].tick:
            latest = (msg, time.monotonic())
            rx_ticks += 1
    subscriber = ChannelSubscriber(hw["state_topic"], LowState_)
    subscriber.Init(receive, 10)
    command = unitree_hg_msg_dds__LowCmd_()
    remote = RemoteController()
    crc = CRC()
    for motor in command.motor_cmd:
        motor.mode = 0
        motor.kp = motor.kd = motor.tau = motor.q = motor.dq = 0.0
    command.mode_pr = hw["mode_pr"]
    command.mode_machine = hw["mode_machine"]
    published_cmds = 0
    def send():
        nonlocal published_cmds
        command.crc = crc.Crc(command)
        publisher.Write(command)
        published_cmds += 1
    inferred_steps = 0
    max_inference_s = 0.0
    settled_announced = False
    stopped_by_select = False
    started_settle = False
    policy_enabled = False
    try:
        started = time.monotonic()
        while latest is None:
            if time.monotonic() - started > 5:
                if args.sim_bridge:
                    raise TimeoutError(
                        f"No AS2W state received on domain {domain_id} ({args.interface}); "
                        "start simulation/sdk_sim_bridge.py in another terminal first"
                    )
                raise TimeoutError("No AS2W state received")
            time.sleep(0.01)
        if args.execute:
            if not args.sim_bridge:
                from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
                switcher = MotionSwitcherClient()
                switcher.SetTimeout(5)
                switcher.Init()
                status, mode = switcher.CheckMode()
                if status != 0 or mode.get("name"):
                    raise RuntimeError("Manufacturer controller must be released using the verified AS2W procedure")
                # Never call ReleaseMode automatically. No command publisher exists until this check passes.
            else:
                print(f"[SIM-BRIDGE] Loopback domain={domain_id} iface={args.interface}; "
                      "skipping MotionSwitcherClient for local MuJoCo bridge.", flush=True)
            publisher = ChannelPublisher(hw["command_topic"], LowCmd_)
            publisher.Init()
        print(f"EXECUTE ({args.control_mode.upper()}): press Start to interpolate posture, A to enable policy, Select to stop."
              if args.execute else "SHADOW: reading states and inferring; no command publisher.", flush=True)
        started = deadline = time.monotonic()
        enabled_time = None
        initial_q = None
        q_des = np.asarray(cfg["default_dof_pos"])
        dq_des = np.zeros(16)
        next_policy = started
        while time.monotonic() - started < args.seconds:
            msg, received = latest
            now = time.monotonic()
            if now - received > hw["state_timeout"]:
                raise TimeoutError("Robot state is stale")
            if int(msg.mode_machine) != hw["mode_machine"]:
                raise RuntimeError("Unexpected machine mode")
            q = signs * (np.array([msg.motor_state[i].q for i in indices]) - offsets)
            dq = signs * np.array([msg.motor_state[i].dq for i in indices])
            if not np.isfinite(q).all() or not np.isfinite(dq).all():
                raise ValueError("Non-finite motor state")
            remote.set(msg.wireless_remote)
            if remote.button[KeyMap.select]:
                stopped_by_select = True
                print("[STATE] Select pressed -> exiting and sending damping stop.", flush=True)
                break
            if enabled_time is None and remote.button[KeyMap.start]:
                enabled_time, initial_q = now, q.copy()
                started_settle = True
                print(f"[STATE] Start pressed -> interpolating leg posture over {hw['settle_seconds']:.1f}s.",
                      flush=True)
            ready = enabled_time is not None and now - enabled_time >= hw["settle_seconds"]
            if ready and not settled_announced and not policy_enabled:
                settled_announced = True
                print("[STATE] Posture settled -> press A to enable RL policy.", flush=True)
            if ready and not policy_enabled and remote.button[KeyMap.A]:
                policy_enabled = True
                print("[STATE] A pressed -> RL policy ENABLED.", flush=True)
            if now >= next_policy:
                before = time.monotonic()
                if policy_enabled or not args.execute:
                    q_des, dq_des = runtime.step(q, dq, msg.imu_state.quaternion,
                                                msg.imu_state.gyroscope,
                                                remote_velocity_command(remote) if args.command_source == "remote"
                                                else [0.0, 0.0, 0.0])
                    inferred_steps += 1
                elapsed = time.monotonic() - before
                max_inference_s = max(max_inference_s, elapsed)
                if elapsed > hw["max_inference_seconds"]:
                    raise TimeoutError("Inference exceeded verified time budget")
                next_policy = now + cfg["control_dt"]
            if publisher is not None:
                if enabled_time is None:
                    pack_motor_commands(
                        command.motor_cmd, cfg, hw, q, dq, q_des, dq_des, torque_limits,
                        active=False, control_mode=args.control_mode,
                    )
                elif not policy_enabled:
                    ratio = min(1.0, (now - enabled_time) / hw["settle_seconds"])
                    target = initial_q.copy()
                    target[:12] += ratio * (np.asarray(cfg["default_dof_pos"])[:12] - initial_q[:12])
                    pack_motor_commands(
                        command.motor_cmd, cfg, hw, q, dq, target, np.zeros(16), torque_limits,
                        active=True, control_mode=args.control_mode,
                    )
                else:
                    pack_motor_commands(
                        command.motor_cmd, cfg, hw, q, dq, q_des, dq_des, torque_limits,
                        active=True, control_mode=args.control_mode,
                    )
                send()
            deadline += cfg["dt"]
            if time.monotonic() - deadline > hw["state_timeout"]:
                raise TimeoutError("Control loop missed its verified timing budget")
            time.sleep(max(0, deadline-time.monotonic()))
    finally:
        # Best-effort damping is not a replacement for the robot-side watchdog or physical stop.
        if publisher is not None:
            try:
                for j, i in enumerate(indices):
                    command.motor_cmd[i].mode = hw["motor_modes"][j]
                    command.motor_cmd[i].q = 0.0
                    command.motor_cmd[i].tau = 0.0
                    command.motor_cmd[i].kp = 0.0
                    command.motor_cmd[i].kd = hw["damping_kd"][j]
                    command.motor_cmd[i].dq = 0.0
                send()
            finally:
                publisher.Close()
        subscriber.Close()
    print("[SUMMARY] " + json.dumps({
        "execute": args.execute,
        "control_mode": args.control_mode,
        "sim_bridge": args.sim_bridge,
        "domain_id": domain_id,
        "interface": args.interface,
        "rx_ticks": rx_ticks,
        "inferred_steps": inferred_steps,
        "published_cmds": published_cmds,
        "max_inference_ms": round(max_inference_s * 1000.0, 3),
        "started_settle": started_settle,
        "policy_enabled": policy_enabled,
        "stopped_by_select": stopped_by_select,
    }), flush=True)


if __name__ == "__main__":
    main()
