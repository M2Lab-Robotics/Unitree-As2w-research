"""AS2W deployment tools. Preview every command with --dry-run."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".deps"
BUILD = DEPS / "build-cpp"
sys.path.insert(0, str(ROOT))

from deploy.common.bundle import resolve_policy_bundle, validate_dds_target
from deploy.common.config import load_config, validate_hardware
from deploy.common.runtime import PolicyRuntime


def build_commands(args):
    sdk = args.sdk_root or DEPS / "unitree_sdk2"
    if not args.dry_run and not (sdk / "include/unitree/idl/hg/LowState_.hpp").is_file():
        raise ValueError("Unitree SDK2 not found. Set --sdk-root or prepare .deps/unitree_sdk2")
    configure = [
        "cmake", "-S", str(ROOT / "deploy/cpp"), "-B", str(BUILD),
        f"-DUNITREE_SDK2_ROOT={sdk.resolve()}", "-DBUILD_TESTING=ON",
    ]
    ort = args.ort_root
    if ort is None:
        releases = sorted(p for p in DEPS.glob("onnxruntime-*")
                          if (p / "include/onnxruntime_cxx_api.h").is_file())
        if len(releases) > 1:
            raise ValueError("Multiple ONNX Runtime directories. Select one with --ort-root")
        ort = releases[0] if releases else None
    if ort:
        configure.append(f"-DONNXRUNTIME_ROOT={ort.resolve()}")
    if args.mujoco_root:
        configure.append(f"-DMUJOCO_ROOT={args.mujoco_root.resolve()}")
    for name, dirname in (("YAML_CPP", "yaml-cpp"), ("JSON", "json")):
        path = DEPS / "cpp_downloads" / dirname
        if (path / "CMakeLists.txt").is_file():
            configure.append(f"-DFETCHCONTENT_SOURCE_DIR_{name}={path.resolve()}")
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    return [configure, ["cmake", "--build", str(BUILD), "--parallel", str(args.jobs)]]


def duration(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be positive and finite")
    return seconds


def deployment_commands(args):
    policy, config = resolve_policy_bundle(args.bundle, args.config)
    policy, config = policy.resolve(), config.resolve()
    if args.action == "check":
        return [[sys.executable, str(ROOT / "deploy/check.py"), str(policy), "--config", str(config)]]

    sim = args.action == "sim-dds"
    default = "hardware.sim.yaml" if sim else "hardware.local.yaml"
    hardware = (args.hardware or ROOT / "deploy/configs" / default).resolve()
    if not sim and not args.hardware and not hardware.exists():
        if not args.dry_run:
            raise ValueError(f"Missing {hardware}. Copy deploy/configs/hardware.example.yaml "
                             "to deploy/configs/hardware.local.yaml and verify the hardware parameters first.")
        print(f"Preview only. Missing {hardware}", file=sys.stderr)
        hw = {}
    else:
        hw = yaml.safe_load(hardware.read_text())
        if not isinstance(hw, dict):
            raise ValueError("Expected a hardware YAML mapping")
        validate_hardware(hw)
    validate_dds_target(args.interface, hw, sim_bridge=sim, domain_id=args.domain_id)
    common = ["--config", str(config), "--hardware", str(hardware), "--interface", args.interface]
    control = [str(BUILD / "as2w_control"), "--policy", str(policy), *common]
    if sim:
        domain = ["--domain-id", str(args.domain_id)]
        return [
            [str(BUILD / "as2w_sim_bridge"), *common, *domain,
             "--seconds", str(args.seconds), "--auto-sequence"],
            [*control, "--sim-bridge", *domain, "--execute", "--command-source", "remote",
             "--seconds", str(args.seconds + 1)],
        ]
    if args.action == "shadow":
        return [[str(BUILD / "as2w_shadow"), "--policy", str(policy), *common, "--seconds", str(args.seconds)]]
    if args.action == "switch":
        return [[sys.executable, str(ROOT / "deploy/remote_switcher.py"), "--policy", str(policy),
                 *common, "--trace-dir", str(args.trace_dir.resolve())]]
    if args.stage == "hold":
        if args.policy_seconds is not None or (args.seconds is not None and args.seconds > 1.5):
            raise ValueError("hold accepts at most 1.5 seconds and no --policy-seconds")
        limits = ["--seconds", str(args.seconds or 1.5)]
    else:
        limits = ["--seconds", str(args.seconds or 15), "--policy-seconds", str(args.policy_seconds or 5)]
    trace = args.trace_dir.resolve() / f"{args.stage}_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    return [[*control, "--execute", "--control-mode", "pd", "--takeover", "--hold-current",
             "--command-source", "zero", *limits, "--trace", str(trace)]]


def summary(output, marker):
    for line in output.splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise ValueError(f"Missing {marker} in DDS output")


def simulate(commands, args):
    policy, config = resolve_policy_bundle(args.bundle, args.config)
    runtime = PolicyRuntime(policy, load_config(config))
    children = []

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        for cmd in commands:
            if children:
                time.sleep(0.5)
                if children[0].poll() is not None:
                    break
            children.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True))
        outputs = []
        for child in children:
            output, _ = child.communicate(timeout=args.seconds + 10)
            print(output, end="", flush=True)
            outputs.append(output)
        if len(children) != 2 or any(child.returncode for child in children):
            raise ValueError("DDS simulation failed")
    finally:
        signal.signal(signal.SIGTERM, previous)
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.communicate()
    bridge = summary(outputs[0], "[BRIDGE_SUMMARY] ")
    control = summary(outputs[1], "[SUMMARY] ")
    for report in (bridge, control):
        if (report.get("interface") != args.interface or report.get("domain_id") != args.domain_id
                or report.get("reason") != "completed"):
            raise ValueError("DDS process did not complete on the requested interface and domain")
    if (bridge.get("finite_state") is not True or bridge.get("crc_errors") != 0
            or bridge.get("rx_cmds", 0) <= 0 or control.get("policy_enabled") is not True
            or control.get("inferred_steps", 0) <= 0
            or control.get("history_frames") != runtime.history_frames
            or control.get("input_size") != runtime.input_size):
        raise ValueError("DDS summaries failed policy, CRC or state checks")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true")
    actions = parser.add_subparsers(dest="action", required=True)

    def command(name, description):
        part = actions.add_parser(name, help=description, allow_abbrev=False)
        part.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS)
        return part

    build = command("build", "Configure and build the C++ tools")
    build.add_argument("--sdk-root", type=Path)
    build.add_argument("--ort-root", type=Path)
    build.add_argument("--mujoco-root", type=Path)
    build.add_argument("--jobs", type=int, default=4)
    for action, description in (
        ("check", "Check policy integrity and inference offline"),
        ("sim-dds", "Test a local loopback DDS simulation"),
        ("shadow", "Read physical robot state without sending commands"),
        ("switch", "Arm remote control switching on the physical robot"),
        ("run", "Take over the physical robot for a timed stage"),
    ):
        part = command(action, description)
        part.add_argument("bundle", type=Path)
        part.add_argument("--config", type=Path)
        if action == "check":
            continue
        part.add_argument("--hardware", type=Path)
        part.add_argument("--interface", default="lo" if action == "sim-dds" else "enp131s0")
        part.set_defaults(domain_id=0)
        if action == "sim-dds":
            part.add_argument("--domain-id", type=int, default=17)
            part.add_argument("--seconds", type=duration, default=11)
        if action == "shadow":
            part.add_argument("--seconds", type=duration, default=15)
        if action in ("run", "switch"):
            part.add_argument("--trace-dir", type=Path, default=ROOT / "logs/deploy")
        if action == "run":
            part.add_argument("--stage", required=True, choices=("hold", "air", "ground"))
            part.add_argument("--seconds", type=duration)
            part.add_argument("--policy-seconds", type=duration)
    args = parser.parse_args(argv)
    try:
        commands = build_commands(args) if args.action == "build" else deployment_commands(args)
        for cmd in commands:
            print(shlex.join(cmd), flush=True)
        if args.dry_run:
            return 0
        if args.action == "build":
            for cmd in commands:
                subprocess.run(cmd, check=True)
        elif args.action == "sim-dds":
            simulate(commands, args)
        else:
            if args.action == "run":
                args.trace_dir.mkdir(parents=True, exist_ok=True)
            os.execv(commands[0][0], commands[0])
    except (OSError, ValueError, yaml.YAMLError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
