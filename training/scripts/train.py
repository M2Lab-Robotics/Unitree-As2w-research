import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import time
PROCESS_START = time.monotonic()
import os
import sys

from isaaclab.app import AppLauncher
import cli_args

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--distributed", action="store_true", help="Synchronous multi-GPU PPO via torchrun; num_envs is per GPU.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="AS2W-CTS-V2-Step-A0-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--reset-curriculum", "--reset_curriculum", action="store_true",
                    help="Restart CTS v2 curriculum at row zero when resuming a checkpoint.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.reset_curriculum and not args_cli.resume:
    parser.error("--reset-curriculum requires --resume")
if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not args_cli.distributed:
    parser.error("torchrun requires --distributed; independent workers must not write the same logs")
if args_cli.distributed and int(os.environ.get("WORLD_SIZE", "1")) < 2:
    parser.error("--distributed requires torchrun with at least two workers")
if args_cli.distributed and args_cli.video:
    parser.error("Video recording is currently supported only in single-GPU mode")

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
if not any(arg.startswith(("hydra.", "hydra/")) for arg in hydra_args):
    hydra_args = ["hydra.output_subdir=null", "hydra.run.dir=.", "hydra/job_logging=disabled"] + hydra_args
sys.argv = [sys.argv[0]] + hydra_args

# Give concurrent Kit processes distinct engine logs (training logs are rank-0 only).
if args_cli.distributed:
    kit_log = f"/tmp/as2w-kit-rank{os.environ['RANK']}-{os.getpid()}.log"
    args_cli.kit_args += f" --/log/file={kit_log}"

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime


from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

# 将项目根目录加入 sys.path，以便从 scripts/ 运行时能 import as2w_tasks
from pathlib import Path
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Import extensions to set up environment tasks
from as2w_tasks import *  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    rank, world_size = 0, 1
    if args_cli.distributed:
        from loco_rl.distributed import initialize
        rank, world_size, device = initialize()
        env_cfg.sim.device = agent_cfg.device = device
        agent_cfg.seed += rank
        print(f"[AS2W distributed] rank={rank}/{world_size}, device={device}, "
              f"num_envs_per_rank={env_cfg.scene.num_envs}, total_envs={env_cfg.scene.num_envs * world_size}")

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    if not args_cli.distributed:
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    if args_cli.distributed:
        import torch.distributed as dist
        shared = [log_dir if rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        log_dir = shared[0]

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    from as2w_tasks.vec_env import AS2WVecEnvWrapper
    env = AS2WVecEnvWrapper(env)

    from as2w_tasks.validation import validate_environment
    from deploy.common.config import load_config
    validate_environment(env, load_config())

    from loco_rl.curriculum_checkpoint import v2_term
    from loco_rl.runners import OnPolicyRunner
    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device,
        distributed=args_cli.distributed,
    )

    if args_cli.task == "AS2W-CTS-V3-Gait-v0":
        from loco_rl.gait_budget import Budget
        if (not agent_cfg.resume or agent_cfg.pretrained or args_cli.reset_optimizer
                or args_cli.reset_curriculum or not args_cli.distributed or dist.get_world_size() != 2):
            raise ValueError("V3 needs full two-rank resume")
        runner.gait_budget = Budget(log_dir, float(os.getenv("AS2W_V3_START", PROCESS_START)), agent_cfg.device)

    if args_cli.task in ("AS2W-CTS-V4-Blind-v0", "AS2W-CTS-V4-Perceptive-v0"):
        from loco_rl.gait_budget import V4Budget
        if agent_cfg.pretrained or args_cli.reset_optimizer or args_cli.reset_curriculum:
            raise ValueError("V4 requires cold start or full same-branch resume")
        runner.gait_budget = V4Budget(log_dir, float(os.getenv("AS2W_V4_START", PROCESS_START)),
                                      agent_cfg.device, agent_cfg.v31_warmup)
        net = runner.alg.actor_critic
        v2_term(env).v2_signature.update(
            contract=net.v4_contract, blind=net.blind, scan_encoder=net.scan_encoder_type,
            latent_dim=net.latent_dim, grid_ordering=net.grid_ordering,
            mirror=(runner.alg.cts_mirror_coef, runner.alg.cts_mirror_distill),
            warmup=agent_cfg.v31_warmup, seed=agent_cfg.seed-rank,
            roles=(net.teacher_start, net.distill_scope))

    if args_cli.task == "AS2W-CTS-V3-1-Gait-v0":
        from loco_rl.gait_budget import V31Budget
        if agent_cfg.pretrained or args_cli.reset_optimizer or args_cli.reset_curriculum:
            raise ValueError("V3.1 requires cold start or full resume")
        runner.gait_budget = V31Budget(log_dir, float(os.getenv("AS2W_V31_START", PROCESS_START)),
                                       agent_cfg.device, agent_cfg.v31_warmup)
        v2_term(env).v2_signature.update(
            mirror=(runner.alg.cts_mirror_coef, runner.alg.cts_mirror_distill),
            warmup=agent_cfg.v31_warmup, seed=agent_cfg.seed-rank,
            roles=(runner.alg.actor_critic.teacher_start, runner.alg.actor_critic.distill_scope))

    # Snapshot the exact deployment contract beside checkpoints.
    if rank == 0:
        dump_yaml(os.path.join(log_dir, "params", "deploy.yaml"), load_config())

    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        resume_log_root_path = log_root_path
        if agent_cfg.pretrained or args_cli.resume_experiment is not None:
            resume_log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.resume_experiment)
            resume_log_root_path = os.path.abspath(resume_log_root_path)
        # get path to previous checkpoint
        resume_path = None
        if rank == 0:
            resume_path = get_checkpoint_path(resume_log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        if args_cli.distributed:
            shared = [resume_path]
            dist.broadcast_object_list(shared, src=0)
            resume_path = shared[0]
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # Keep the new deployment snapshot faithful to a resumed policy.
        saved_contract = load_config(Path(resume_path).parent / "params" / "deploy.yaml")
        if saved_contract != load_config():
            raise ValueError("Resume checkpoint deployment contract differs from current AS2W configuration")
        # load previously trained model
        runner.load(resume_path, load_optimizer=not args_cli.reset_optimizer, pretrained=agent_cfg.pretrained,
                    reset_curriculum=args_cli.reset_curriculum)

    if args_cli.task in ("AS2W-CTS-V3-1-Gait-v0", "AS2W-CTS-V4-Blind-v0", "AS2W-CTS-V4-Perceptive-v0"):
        agent_cfg.max_iterations = runner.gait_budget.remaining(runner.current_learning_iteration,
                                                                agent_cfg.max_iterations)
        run_file_var = "AS2W_V31_RUN_FILE" if args_cli.task == "AS2W-CTS-V3-1-Gait-v0" else "AS2W_V4_RUN_FILE"
        if rank == 0:
            (Path(log_dir)/"start_iteration").write_text(str(runner.current_learning_iteration))
            if os.getenv(run_file_var):
                marker = Path(os.environ[run_file_var])
                temporary = marker.with_suffix(".tmp")
                temporary.write_text(log_dir)
                temporary.replace(marker)
        if not agent_cfg.max_iterations:
            env.close()
            return
    elif hasattr(runner, "gait_budget"):
        remaining = 19000 - runner.current_learning_iteration
        if not 0 < remaining <= 4000:
            raise ValueError("Outside V3 update budget")
        agent_cfg.max_iterations = min(remaining, agent_cfg.max_iterations)
        if rank == 0 and os.getenv("AS2W_V3_RUN_FILE"):
            (Path(log_dir)/"start_iteration").write_text(str(runner.current_learning_iteration))
            marker = Path(os.environ["AS2W_V3_RUN_FILE"])
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(log_dir)
            temporary.replace(marker)
    # dump the configuration into log-directory
    if rank == 0:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
        dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    # A straight-lane episode must start with the full approach and hold budget.
    curriculum_v2 = v2_term(env)
    init_random_ep = (curriculum_v2 is None) or bool(getattr(curriculum_v2, "randomize_initial_ep_len", False))
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=init_random_ep)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        simulation_app.close()
