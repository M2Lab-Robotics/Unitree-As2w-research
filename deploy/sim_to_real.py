"""Python SDK deployment adapter, adapted from LocoWheeledLegged.

Default is shadow inference (no command publisher). --execute additionally needs
verified AS2W hardware parameters and a released manufacturer controller.
"""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import yaml
from deploy.common.runtime import (ROOT, DEFAULT_CONFIG, load_config, validate_hardware,
                                   PolicyRuntime, pd_torque, remote_velocity_command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware", type=Path, default=ROOT / "deploy/configs/hardware.example.yaml")
    parser.add_argument("--interface", required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--execute", action="store_true", help="Publish only after verified hardware setup")
    parser.add_argument("--command-source", choices=("zero", "remote"), default="zero",
                        help="Zero velocity or bounded robot remote-controller velocity")
    args = parser.parse_args()
    if args.interface == "lo" or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Select a physical robot interface and a finite positive duration")
    cfg = load_config(args.config)
    hw = yaml.safe_load(args.hardware.read_text())
    validate_hardware(hw)  # Runs before importing SDK or opening any communication.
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
    ChannelFactoryInitialize(0, args.interface)
    publisher = None
    latest = None
    def receive(msg):
        nonlocal latest
        if latest is None or msg.tick != latest[0].tick:
            latest = (msg, time.monotonic())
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
    def send():
        command.crc = crc.Crc(command)
        publisher.Write(command)
    try:
        started = time.monotonic()
        while latest is None:
            if time.monotonic() - started > 5:
                raise TimeoutError("No AS2W state received")
            time.sleep(0.01)
        if args.execute:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            switcher = MotionSwitcherClient()
            switcher.SetTimeout(5)
            switcher.Init()
            status, mode = switcher.CheckMode()
            if status != 0 or mode.get("name"):
                raise RuntimeError("Manufacturer controller must be released using the verified AS2W procedure")
            # Never call ReleaseMode automatically. No command publisher exists until this check passes.
            publisher = ChannelPublisher(hw["command_topic"], LowCmd_)
            publisher.Init()
        print("EXECUTE: press Start to interpolate posture, A to enable policy, Select to stop."
              if args.execute else "SHADOW: reading states and inferring; no command publisher.", flush=True)
        started = deadline = time.monotonic()
        enabled_time = None
        initial_q = None
        policy_enabled = False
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
                break
            if enabled_time is None and remote.button[KeyMap.start]:
                enabled_time, initial_q = now, q.copy()
            ready = enabled_time is not None and now - enabled_time >= hw["settle_seconds"]
            if ready and remote.button[KeyMap.A]:
                policy_enabled = True
            if now >= next_policy:
                before = time.monotonic()
                if policy_enabled or not args.execute:
                    q_des, dq_des = runtime.step(q, dq, msg.imu_state.quaternion,
                                                msg.imu_state.gyroscope,
                                                remote_velocity_command(remote) if args.command_source == "remote"
                                                else [0.0, 0.0, 0.0])
                if time.monotonic() - before > hw["max_inference_seconds"]:
                    raise TimeoutError("Inference exceeded verified time budget")
                next_policy = now + cfg["control_dt"]
            if publisher is not None:
                if enabled_time is None:
                    torque = np.zeros(16)
                elif not policy_enabled:
                    ratio = min(1.0, (now - enabled_time)/hw["settle_seconds"])
                    target = initial_q.copy()
                    target[:12] += ratio * (np.asarray(cfg["default_dof_pos"])[:12] - initial_q[:12])
                    torque = pd_torque(cfg, q, dq, target, np.zeros(16))
                else:
                    torque = pd_torque(cfg, q, dq, q_des, dq_des)
                torque = np.clip(torque, -torque_limits, torque_limits)
                for j, i in enumerate(indices):
                    command.motor_cmd[i].mode = hw["motor_modes"][j]
                    command.motor_cmd[i].tau = float(signs[j]*torque[j])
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
                    command.motor_cmd[i].tau = 0.0
                    command.motor_cmd[i].kp = 0.0
                    command.motor_cmd[i].kd = hw["damping_kd"][j]
                    command.motor_cmd[i].dq = 0.0
                send()
            finally:
                publisher.Close()
        subscriber.Close()


if __name__ == "__main__":
    main()
