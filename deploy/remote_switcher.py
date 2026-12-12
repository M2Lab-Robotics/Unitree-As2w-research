"""Remote-controller mode switcher between manufacturer AI mode and AS2W C++ RL control.

Stands by in 100% read-only mode subscribing to rt/lowstate. When the operator
holds the trigger combo (default: R1 + Start for 0.3s) while the robot is upright
and stationary, launches C++ `as2w_control` with seamless takeover and unlimited
duration. Pressing Select (or L1 + X) on the remote stops RL, sends damping,
restores manufacturer `ai` mode, and returns this daemon to standby.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from deploy.common.remote_controller import KeyMap, RemoteController
from deploy.common.runtime import DEFAULT_CONFIG, ROOT, load_config, validate_hardware

DEFAULT_CONTROL_BIN = ROOT / ".deps/build-cpp/as2w_control"
TRIGGER_CHOICES = ("r1+start", "r1+a", "l1+y", "f1")


def is_trigger_pressed(remote: RemoteController, trigger: str = "r1+start") -> bool:
    """Return True when the configured RL-entry combo is held on the remote."""
    b = remote.button
    if trigger == "r1+start":
        return bool(b[KeyMap.R1] and b[KeyMap.start])
    if trigger == "r1+a":
        return bool(b[KeyMap.R1] and b[KeyMap.A])
    if trigger == "l1+y":
        return bool(b[KeyMap.L1] and b[KeyMap.Y])
    if trigger == "f1":
        return bool(b[KeyMap.F1])
    raise ValueError(f"Unsupported trigger combo: {trigger}")


def is_stop_pressed(remote: RemoteController) -> bool:
    """Match C++ hg_command.hpp decode_remote stop condition (Select or L1+X)."""
    b = remote.button
    return bool(b[KeyMap.select] or (b[KeyMap.L1] and b[KeyMap.X]))


def check_entry_safety(msg, hw: dict, *, sim_bridge: bool = False) -> tuple[bool, str]:
    """Verify mode, motor health, stationary joints, and upright posture before RL takeover."""
    if int(msg.mode_machine) != int(hw["mode_machine"]) or int(msg.mode_pr) != int(hw["mode_pr"]):
        return False, f"unexpected mode (machine={msg.mode_machine}, pr={msg.mode_pr})"

    indices = hw["motor_indices"]
    modes = hw["motor_modes"]
    for j, idx in enumerate(indices):
        ms = msg.motor_state[idx]
        if int(ms.mode) != int(modes[j]):
            return False, f"motor[{idx}] mode={ms.mode} != {modes[j]}"
        q, dq = float(ms.q), float(ms.dq)
        if not (math.isfinite(q) and math.isfinite(dq)):
            return False, f"motor[{idx}] non-finite q/dq"
        if abs(dq) >= 1.0:
            return False, f"motor[{idx}] moving (dq={dq:+.2f} rad/s)"

    quat = [float(v) for v in msg.imu_state.quaternion]
    if len(quat) != 4 or not all(math.isfinite(v) for v in quat):
        return False, "non-finite IMU quaternion"
    norm2 = sum(v * v for v in quat)
    if norm2 < 1e-12:
        return False, "zero-norm IMU quaternion"
    if not sim_bridge:
        cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2) / norm2))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        if tilt_deg >= 15.0:
            return False, f"body tilt {tilt_deg:.1f}° >= 15.0°"
    return True, "ok"


def build_control_cmd(args: argparse.Namespace, *, trace_path: Path | None = None) -> list[str]:
    """Build the C++ `as2w_control` command line for remote-switched RL sessions."""
    cmd = [
        str(args.control_bin),
        "--policy", str(args.policy),
        "--config", str(args.config),
        "--hardware", str(args.hardware),
        "--interface", str(args.interface),
        "--execute",
        "--control-mode", str(args.control_mode),
        "--command-source", str(args.command_source),
        "--seconds", "0",
        "--policy-seconds", "0",
    ]
    if args.sim_bridge:
        domain_id = 1 if args.domain_id is None else args.domain_id
        cmd.extend(["--sim-bridge", "--domain-id", str(domain_id)])
    else:
        cmd.extend(["--takeover", "--hold-current"])
    if not args.no_auto_enter:
        cmd.append("--auto-enter")
    if trace_path is not None:
        cmd.extend(["--trace", str(trace_path)])
    return cmd


def _run_control_session(cmd: list[str]) -> tuple[int, dict | None, bool]:
    """Launch as2w_control, stream its output, and forward SIGINT/SIGTERM cleanly."""
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    interrupted = False
    summary = None
    assert proc.stdout is not None
    while True:
        try:
            line = proc.stdout.readline()
            if not line:
                break
            print(line, end="", flush=True)
            if line.startswith("[SUMMARY] "):
                try:
                    summary = json.loads(line[len("[SUMMARY] "):].strip())
                except json.JSONDecodeError:
                    pass
        except KeyboardInterrupt:
            interrupted = True
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
    rc = proc.wait()
    return rc, summary, interrupted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--interface", default="enp131s0")
    parser.add_argument("--control-bin", type=Path, default=DEFAULT_CONTROL_BIN)
    parser.add_argument("--control-mode", choices=("pd", "tau"), default="pd")
    parser.add_argument("--command-source", choices=("remote", "zero"), default="remote")
    parser.add_argument("--trigger", choices=TRIGGER_CHOICES, default="r1+start",
                        help="Remote button combo held to switch from AI to RL (default: r1+start)")
    parser.add_argument("--hold-seconds", type=float, default=0.3,
                        help="Required hold duration for trigger combo (default: 0.3s)")
    parser.add_argument("--cooldown-seconds", type=float, default=3.0,
                        help="Cooldown after returning to AI before allowing re-entry (default: 3.0s)")
    parser.add_argument("--no-auto-enter", action="store_true",
                        help="Require pressing A after 3s settle instead of auto-entering RL")
    parser.add_argument("--trace-dir", type=Path, default=None,
                        help="Optional directory to save per-session JSONL traces")
    parser.add_argument("--sim-bridge", action="store_true",
                        help="Local MuJoCo DDS bridge mode (requires --interface lo and domain > 0)")
    parser.add_argument("--domain-id", type=int, default=None)
    args = parser.parse_args()

    if args.sim_bridge:
        if args.interface != "lo":
            parser.error("--sim-bridge requires --interface lo")
        domain_id = 1 if args.domain_id is None else args.domain_id
        if domain_id <= 0:
            parser.error("--sim-bridge requires a positive --domain-id")
    else:
        if args.interface == "lo":
            parser.error("Physical robot mode requires a physical network interface")
        if args.domain_id not in (None, 0):
            parser.error("--domain-id is only configurable with --sim-bridge")
        domain_id = 0

    if not args.control_bin.is_file() or not os.access(args.control_bin, os.X_OK):
        raise FileNotFoundError(f"Executable not found: {args.control_bin}")
    if not args.policy.is_file() or not args.config.is_file():
        raise FileNotFoundError("Policy ONNX or config YAML not found")

    load_config(args.config)
    hw = yaml.safe_load(args.hardware.read_text())
    validate_hardware(hw)
    is_sim_hw = bool(hw.get("sim_only", False))
    if args.sim_bridge and not is_sim_hw:
        raise ValueError("--sim-bridge requires sim_only: true hardware config")
    if not args.sim_bridge and is_sim_hw:
        raise ValueError("Refusing sim_only hardware config without --sim-bridge")

    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(domain_id, args.interface)
    latest = None
    remote = RemoteController()

    def on_state(msg):
        nonlocal latest
        if latest is None or msg.tick != latest[0].tick:
            latest = (msg, time.monotonic())

    def open_subscriber():
        nonlocal latest
        latest = None
        sub = ChannelSubscriber(hw["state_topic"], LowState_)
        sub.Init(on_state, 10)
        return sub

    sub = open_subscriber()
    stop_flag = False

    def handle_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, handle_sig)

    print(
        f"[SWITCHER] Standby (READ-ONLY) on {args.interface} domain={domain_id}\n"
        f"  切入 RL 策略: 静止站稳后按住 [{args.trigger.upper()}] {args.hold_seconds:.1f}s\n"
        f"  切回原厂 AI : 运行中按 [Select] 或 [L1+X]（退出后自动恢复原厂 AI，再按 L2+A 起立）\n"
        f"  退出守护程序: Ctrl+C",
        flush=True,
    )

    hold_start = None
    wait_release = False
    cooldown_until = 0.0
    last_warn = 0.0

    try:
        while not stop_flag:
            now = time.monotonic()
            if latest is None or (now - latest[1]) > float(hw["state_timeout"]):
                hold_start = None
                time.sleep(0.02)
                continue

            msg, _ = latest
            remote.set(msg.wireless_remote)
            trig = is_trigger_pressed(remote, args.trigger) and not is_stop_pressed(remote)

            if wait_release:
                if not trig:
                    wait_release = False
                hold_start = None
                time.sleep(0.02)
                continue

            if now < cooldown_until or not trig:
                hold_start = None
                time.sleep(0.02)
                continue

            if hold_start is None:
                hold_start = now
                time.sleep(0.02)
                continue

            if now - hold_start < args.hold_seconds:
                time.sleep(0.02)
                continue

            ok, reason = check_entry_safety(msg, hw, sim_bridge=args.sim_bridge)
            if not ok:
                if now - last_warn > 1.5:
                    print(f"[SWITCHER] 暂不可切入 RL ({reason})；请保持静止站稳后再试。", flush=True)
                    last_warn = now
                wait_release = True
                hold_start = None
                time.sleep(0.05)
                continue

            # Launch RL session (hand over DDS receive cleanly first).
            sub.Close()
            trace_path = (
                args.trace_dir / f"rl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
                if args.trace_dir is not None else None
            )
            cmd = build_control_cmd(args, trace_path=trace_path)
            print("\n" + "=" * 70, flush=True)
            print(f"[SWITCHER] 检测到 [{args.trigger.upper()}] -> 正在切入 C++ RL ({args.control_mode.upper()})...", flush=True)
            print("[SWITCHER] 运行期间随时按遥控器 [Select] 或 [L1+X] 即可阻尼退出并恢复原厂 AI。", flush=True)
            print("=" * 70, flush=True)

            rc, summary, child_interrupted = _run_control_session(cmd)
            if child_interrupted or stop_flag:
                print("\n[SWITCHER] 收到中断信号，守护程序退出。", flush=True)
                return rc

            if summary is None:
                print(f"[SWITCHER][ALERT] as2w_control 异常退出 (rc={rc}) 且无 SUMMARY，停止守护程序。", flush=True)
                return 1

            fault = bool(summary.get("motor_feedback_fault", False))
            restored = True if args.sim_bridge else bool(summary.get("restore_confirmed", False))
            reason_str = str(summary.get("reason", ""))
            clean_reasons = {"stopped_by_select", "completed", "policy_duration_reached", "interrupted"}
            if rc != 0 or fault or not restored or reason_str not in clean_reasons:
                print(
                    f"[SWITCHER][ALERT] 会话非正常结束 (rc={rc}, reason={reason_str}, "
                    f"fault={fault}, restore_confirmed={restored})，为安全已退出守护。",
                    flush=True,
                )
                return 1

            print(
                f"\n[SWITCHER] 已退出 RL (reason={reason_str})，"
                f"{'本地仿真已复位' if args.sim_bridge else '原厂 AI 已恢复；可按 L2+A 重新起立'}。"
                f" 冷却 {args.cooldown_seconds:.1f}s 后恢复遥控待机...",
                flush=True,
            )
            sub = open_subscriber()
            wait_release = True
            hold_start = None
            cooldown_until = time.monotonic() + args.cooldown_seconds
    except KeyboardInterrupt:
        print("\n[SWITCHER] 收到 Ctrl+C，守护程序已退出。", flush=True)
    finally:
        try:
            sub.Close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
