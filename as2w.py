"""AS2W 实验入口。训练和 Isaac 回放使用服务器环境，MuJoCo 使用本地环境。"""
import argparse
import os
from pathlib import Path
import re
import shlex
import sys

import yaml

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
LOGS = ROOT / "logs/rsl_rl"
TRAIN_PYTHON = ".venv-train/bin/python"
SCENES = {"flat": "as2w_model/plane_terrain.xml", "rough": "as2w_model/scene_terrain.xml"}


def experiment_config(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"无效的实验名：{name}")
    path = EXPERIMENTS / name / "config.yaml"
    archived = EXPERIMENTS / "archive" / name / "config.yaml"
    if archived.is_file():
        if path.is_file():
            raise ValueError(f"实验名 {name} 与归档重复，请为新实验改名以隔离训练记录")
        path = archived
    if not path.is_file():
        raise ValueError(f"找不到实验 {name}，用 list --all 查看所有实验")
    cfg = yaml.safe_load(path.read_text())
    required = {"task", "play_task", "num_envs", "max_iterations", "seed"}
    if not isinstance(cfg, dict) or not required <= cfg.keys() or cfg.keys() - required - {"ppo"}:
        raise ValueError(f"{path} 字段有误，请参考 experiments/README.md")
    for key in ("task", "play_task"):
        if not isinstance(cfg[key], str) or not cfg[key].startswith("AS2W-"):
            raise ValueError(f"{key} 需要 AS2W 任务名")
    for key in ("num_envs", "max_iterations", "seed"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "seed" else 1):
            raise ValueError(f"{key} 需要有效的整数")
    if not isinstance(cfg.get("ppo", {}), dict):
        raise ValueError("ppo 应为参数名和数值组成的映射")
    return cfg


def _resolve_checkpoint(exp, ckpt, run=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", exp):
        raise ValueError(f"无效的实验名：{exp}")
    root = LOGS / exp
    filename = f"model_{ckpt}.pt"
    if run:
        if Path(run).name != run or run == "..":
            raise ValueError("--run 只接受运行目录名")
        run_dir = root / run
    else:
        matches = sorted(path.parent for path in root.glob(f"*/{filename}"))
        if len(matches) != 1:
            names = ", ".join(path.name for path in matches) or "无"
            raise ValueError(f"{root} 下含 {filename} 的运行目录有 {names}。请核对轮数或用 --run 指定目录")
        run_dir = matches[0]
    checkpoint = run_dir / filename
    if not checkpoint.is_file():
        raise ValueError(f"找不到 {checkpoint}")
    return run_dir, checkpoint


def train_command(args, cfg):
    dual = getattr(args, "dual", False)
    gpus = getattr(args, "gpus", None)
    if gpus is not None and gpus < 1:
        raise ValueError("--gpus 必须为正整数")
    if dual and gpus is not None and gpus != 2:
        raise ValueError("--dual 不能与 --gpus (非 2) 同时使用")
    num_gpus = gpus if gpus is not None else (2 if dual else 1)
    script = "training/run_distributed.sh" if num_gpus >= 2 else "training/run.sh"
    command = ["bash", script]
    if num_gpus >= 2:
        command.extend(["--nproc", str(num_gpus)])
    command.extend(["--task", cfg["task"], "--experiment_name", args.exp])
    envs = args.num_envs if args.num_envs is not None else cfg["num_envs"]
    iterations = args.iterations if args.iterations is not None else cfg["max_iterations"]
    if envs < 1 or iterations < 1:
        raise ValueError("环境数和训练轮数必须为正整数")
    command.extend(["--num_envs", str(envs), "--max_iterations", str(iterations), "--seed", str(cfg["seed"])])
    run_name = getattr(args, "run_name", None)
    if run_name:
        command.extend(["--run_name", run_name])
    ckpt = getattr(args, "ckpt", None)
    run = getattr(args, "run", None)
    resume_exp = getattr(args, "resume_exp", None)
    reset_optimizer = getattr(args, "reset_optimizer", False)
    reset_curriculum = getattr(args, "reset_curriculum", False)
    pretrained = getattr(args, "pretrained", False)
    if ckpt is None and (run or resume_exp or reset_optimizer or reset_curriculum or pretrained):
        raise ValueError("--run、--resume-exp、--reset-optimizer、--reset-curriculum 和 --pretrained 需要配合 --ckpt 使用")
    if reset_optimizer and pretrained:
        raise ValueError("--reset-optimizer 和 --pretrained 不能同时使用")
    if ckpt is not None:
        src_exp = resume_exp or args.exp
        run_dir, checkpoint = _resolve_checkpoint(src_exp, ckpt, run)
        command.extend([
            "--resume", "--resume_experiment", src_exp,
            "--load_run", re.escape(run_dir.name) + "$",
            "--checkpoint", re.escape(checkpoint.name) + "$",
        ])
        if reset_optimizer:
            command.append("--reset_optimizer")
        if reset_curriculum:
            command.append("--reset-curriculum")
        if pretrained:
            command.append("--pretrained")
    for key, value in cfg.get("ppo", {}).items():
        if not isinstance(key, str) or not key.isidentifier() or type(value) not in (float, int, bool):
            raise ValueError(f"PPO 参数 {key} 应使用数值或布尔值")
        command.append(f"agent.algorithm.{key}={str(value).lower()}")
    if cfg["task"] in ("AS2W-CTS-V4-Blind-v0", "AS2W-CTS-V4-Perceptive-v0"):
        if (num_gpus != 2 or envs != 2048 or reset_optimizer or reset_curriculum or pretrained
                or iterations > 15000 or (resume_exp and resume_exp != args.exp)):
            raise ValueError("V4 需要双卡、每卡 2048 环境、冷启或同分支完整续训，最多 15000 轮")
        command = [".venv/bin/python", "-m", "simulation.manage_gait_v4", *command]
    if cfg["task"] == "AS2W-CTS-V3-1-Gait-v0":
        if (num_gpus != 2 or envs != 2048 or reset_optimizer or reset_curriculum or pretrained
                or iterations > 15000 or (resume_exp and resume_exp != args.exp)):
            raise ValueError("V3.1 需要双卡、每卡 2048 环境、冷启或同实验完整续训，最多 15000 轮")
        command = [".venv/bin/python", "-m", "simulation.manage_gait_v3_1", *command]
    if cfg["task"] == "AS2W-CTS-V3-Gait-v0":
        if (num_gpus != 2 or envs != 2048 or ckpt is None or reset_optimizer
                or reset_curriculum or pretrained or iterations > 4000):
            raise ValueError("V3 需要双卡、每卡 2048 环境、完整续训，最多新增 4000 轮")
        command = [".venv/bin/python", "-m", "simulation.manage_gait_v3", *command]
    return command


def checkpoint_command(args, cfg):
    run, checkpoint = _resolve_checkpoint(args.exp, args.ckpt, args.run)
    filename = checkpoint.name
    if args.action == "play":
        # Isaac Lab 用正则表达式匹配运行目录与文件名。
        return [TRAIN_PYTHON, "training/scripts/play.py", "--task", cfg["play_task"],
                "--experiment_name", args.exp, "--load_run", re.escape(run.name) + "$",
                "--checkpoint", re.escape(filename) + "$", "--num_envs", str(args.num_envs)]
    output = Path("policies") / args.exp / run.name / str(args.ckpt) / "policy.onnx"
    return [TRAIN_PYTHON, "training/scripts/export_policy.py", str(checkpoint), "--output", str(output)]


def simulation_command(args):
    bundle = args.bundle
    for filename in ("policy.onnx", "policy.yaml", "policy.json"):
        if not (bundle / filename).is_file():
            raise ValueError(f"缺少 {bundle / filename}，请提供同次导出的策略目录")
    cfg = yaml.safe_load((bundle / "policy.yaml").read_text())
    if not isinstance(cfg, dict):
        raise ValueError("policy.yaml 应为策略配置映射")
    if "joints" in cfg and "input" in cfg:
        command = [sys.executable, "simulation/sim_himloco.py", str(bundle)]
    elif "joint_names" in cfg:
        command = [sys.executable, "simulation/sim_to_sim.py", "--policy", str(bundle / "policy.onnx"),
                   "--config", str(bundle / "policy.yaml")]
        if not args.headless:
            command.append("--keyboard")
    else:
        raise ValueError("无法识别 policy.yaml，请检查 AS2W 或 HIMLoco 导出格式")
    if args.scene:
        command.extend(["--scene", SCENES[args.scene]])
    if args.headless:
        command.append("--headless")
    if args.seconds is not None:
        command.extend(["--seconds", str(args.seconds)])
    return command + ["--command", *map(str, args.command)]


def runtime_env(action, base_env=None):
    env = dict(os.environ if base_env is None else base_env)
    if action in {"train", "play"}:
        host_libs = ROOT / ".deps/host-libs/usr/lib/x86_64-linux-gnu"
        if host_libs.is_dir():
            host_libs_str = str(host_libs)
            current = env.get("LD_LIBRARY_PATH", "")
            parts = [p for p in current.split(":") if p]
            if host_libs_str not in parts:
                env["LD_LIBRARY_PATH"] = ":".join([host_libs_str, *parts])
        runtime_dir = ROOT / ".deps/runtime"
        if runtime_dir.is_dir():
            env.setdefault("XDG_RUNTIME_DIR", str(runtime_dir))
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    actions = parser.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", help="列出当前实验、训练记录和本地策略")
    listing.add_argument("--all", action="store_true", help="包含归档配置、历史训练和所有本地策略")
    train = actions.add_parser("train", help="按实验配置训练")
    train.add_argument("--gpus", type=int, default=None, help="使用 GPU 数量（>=2 时启用多卡同步 PPO）")
    train.add_argument("--dual", action="store_true", help="双卡同步 PPO（等价于 --gpus 2）")
    train.add_argument("--num-envs", type=int, help="覆盖每卡环境数")
    train.add_argument("--iterations", type=int, help="覆盖训练轮数")
    train.add_argument("--ckpt", type=int, help="从指定轮数 model_N.pt 续训")
    train.add_argument("--run", help="续训来源运行目录名")
    train.add_argument("--resume-exp", help="跨实验续训时的来源实验名，默认同 --exp")
    train.add_argument("--run-name", help="本次训练运行目录后缀")
    train.add_argument("--reset-optimizer", action="store_true", help="续训时只加载模型权重，重置优化器状态并使用当前配置学习率")
    train.add_argument("--reset-curriculum", action="store_true", help="续训时重新初始化地形课程")
    train.add_argument("--pretrained", action="store_true", help="仅加载 actor 权重")
    play = actions.add_parser("play", help="在 Isaac Lab 回放检查点")
    play.add_argument("--num-envs", type=int, default=1, help="并行回放环境数")
    export = actions.add_parser("export", help="导出策略到 policies/实验名/运行目录/轮数")
    for sub in (train, play, export):
        sub.add_argument("--exp", required=True, help="实验名，归档实验也使用原名")
    for sub in (play, export):
        sub.add_argument("--ckpt", required=True, type=int, help="model_N.pt 中的 N")
        sub.add_argument("--run", help="多次训练含同一轮数时指定运行目录名")
    sim = actions.add_parser("sim", help="在 MuJoCo 回放本地策略")
    sim.add_argument("bundle", type=Path, help="包含 policy.onnx、policy.yaml、policy.json 的目录")
    sim.add_argument("--scene", choices=SCENES)
    sim.add_argument("--headless", action="store_true")
    sim.add_argument("--seconds", type=float)
    sim.add_argument("--command", type=float, nargs=3, default=[0, 0, 0], metavar=("VX", "VY", "WZ"))
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.action == "list":
        active = {path.parent.name for path in EXPERIMENTS.glob("*/config.yaml")}
        for name in sorted(active):
            print("实验", name)
        if args.all:
            for path in sorted((EXPERIMENTS / "archive").glob("*/config.yaml")):
                print("归档", path.parent.name)
        for path in sorted(LOGS.glob("*/*")):
            if path.is_dir() and (args.all or path.parent.name in active):
                print("训练", path.relative_to(ROOT))
        directories = [Path("policies"), Path("exports")] if args.all else [
            Path("policies") / name for name in sorted(active)
        ]
        for directory in directories:
            for path in sorted(directory.rglob("policy.onnx")):
                print("策略", path.parent)
        return
    try:
        if args.action == "sim":
            command = simulation_command(args)
        else:
            cfg = experiment_config(args.exp)
            if args.action == "train":
                command = train_command(args, cfg)
            else:
                command = checkpoint_command(args, cfg)
    except (ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if args.action != "sim" and not Path(TRAIN_PYTHON).is_file():
        parser.error("缺少 .venv-train，请在训练服务器先运行 bash training/setup_server.sh")
    os.execvpe(command[0], command, runtime_env(args.action))


if __name__ == "__main__":
    main()
