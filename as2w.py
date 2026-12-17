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
    path = EXPERIMENTS / name / "config.yaml"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not path.is_file():
        raise ValueError(f"找不到实验 {name}，用 list 查看已有实验")
    cfg = yaml.safe_load(path.read_text())
    required = {"task", "play_task", "num_envs", "max_iterations", "seed"}
    if not isinstance(cfg, dict) or not required <= cfg.keys() or cfg.keys() - required - {"ppo"}:
        raise ValueError(f"{path} 字段有误，请参考 experiments/v1_flat_mlp/config.yaml")
    for key in ("task", "play_task"):
        if not isinstance(cfg[key], str) or not cfg[key].startswith("AS2W-"):
            raise ValueError(f"{key} 需要 AS2W 任务名")
    for key in ("num_envs", "max_iterations", "seed"):
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "seed" else 1):
            raise ValueError(f"{key} 需要有效的整数")
    if not isinstance(cfg.get("ppo", {}), dict):
        raise ValueError("ppo 应为参数名和数值组成的映射")
    return cfg


def train_command(args, cfg):
    script = "training/run_distributed.sh" if args.dual else "training/run.sh"
    command = ["bash", script]
    if args.gpus is not None:
        if not args.dual:
            raise ValueError("--gpus 需要与 --dual 一起使用")
        gpu_ids = args.gpus.split(",")
        if not re.fullmatch(r"[0-9]+,[0-9]+", args.gpus) or int(gpu_ids[0]) == int(gpu_ids[1]):
            raise ValueError("--gpus 需要两个不同的 NVIDIA GPU 编号，例如 0,4")
        command.extend(["--gpus", args.gpus])
    command.extend(["--task", cfg["task"], "--experiment_name", args.exp])
    envs = args.num_envs if args.num_envs is not None else cfg["num_envs"]
    iterations = args.iterations if args.iterations is not None else cfg["max_iterations"]
    if envs < 1 or iterations < 1:
        raise ValueError("环境数和训练轮数必须为正整数")
    command.extend(["--num_envs", str(envs), "--max_iterations", str(iterations), "--seed", str(cfg["seed"])])
    for key, value in cfg.get("ppo", {}).items():
        if not isinstance(key, str) or not key.isidentifier() or type(value) not in (float, int, bool):
            raise ValueError(f"PPO 参数 {key} 应使用数值或布尔值")
        command.append(f"agent.algorithm.{key}={str(value).lower()}")
    return command


def checkpoint_command(args, cfg):
    root = LOGS / args.exp
    filename = f"model_{args.ckpt}.pt"
    if args.run:
        if Path(args.run).name != args.run or args.run == "..":
            raise ValueError("--run 只接受运行目录名")
        run = root / args.run
    else:
        matches = sorted(path.parent for path in root.glob(f"*/{filename}"))
        if len(matches) != 1:
            names = ", ".join(path.name for path in matches) or "无"
            raise ValueError(f"{root} 下含 {filename} 的运行目录有 {names}。请核对轮数或用 --run 指定目录")
        run = matches[0]
    checkpoint = run / filename
    if not checkpoint.is_file():
        raise ValueError(f"找不到 {checkpoint}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="列出实验、训练记录和本地策略")
    train = actions.add_parser("train", help="按实验配置训练")
    train.add_argument("--dual", action="store_true", help="双卡同步 PPO")
    train.add_argument("--gpus", help="用于双卡训练的两个 nvidia-smi 编号，例如 0,4")
    train.add_argument("--num-envs", type=int, help="覆盖每卡环境数")
    train.add_argument("--iterations", type=int, help="覆盖训练轮数")
    play = actions.add_parser("play", help="在 Isaac Lab 回放检查点")
    play.add_argument("--num-envs", type=int, default=1, help="并行回放环境数")
    export = actions.add_parser("export", help="导出策略到 policies/实验名/运行目录/轮数")
    for sub in (train, play, export):
        sub.add_argument("--exp", required=True, help="experiments 下的目录名")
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
        for path in sorted(EXPERIMENTS.glob("*/config.yaml")):
            print("实验", path.parent.name)
        for path in sorted(LOGS.glob("*/*")):
            if path.is_dir():
                print("训练", path.relative_to(ROOT))
        for directory in (Path("policies"), Path("exports")):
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
    env = os.environ.copy()
    if args.action in {"train", "play"}:
        host_libs = ROOT / ".deps/host-libs/usr/lib/x86_64-linux-gnu"
        if host_libs.is_dir():
            search_path = env.get("LD_LIBRARY_PATH")
            env["LD_LIBRARY_PATH"] = f"{host_libs}:{search_path}" if search_path else str(host_libs)
        runtime_dir = ROOT / ".deps/runtime"
        if runtime_dir.is_dir():
            env.setdefault("XDG_RUNTIME_DIR", str(runtime_dir))
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
