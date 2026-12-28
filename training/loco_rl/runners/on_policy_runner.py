# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import statistics
import time
import torch
import torch.distributed as dist
from collections import deque
from pathlib import Path
from loco_rl.gait_budget import Budget, ramp

import loco_rl
from loco_rl.algorithms import PPO
from loco_rl.curriculum_checkpoint import check_save_schedule, collect_curriculum, restore_curriculum, v2_term
from loco_rl.distributed import assert_synchronized, gather_training_metrics, validate_rollout_settings
from loco_rl.env import VecEnv
from loco_rl.modules import ActorCritic, ActorCriticRecurrent, EmpiricalNormalization
from loco_rl.modules.cts_actor_critic import CTSActorCritic, teacher_mask
from loco_rl.modules.perceptive_cts_actor_critic import PerceptiveCTSActorCritic
from loco_rl.modules.history_actor_critic import HistoryActorCritic, RoughActorCritic
from loco_rl.utils import store_code_state


class OnPolicyRunner:
    """On-policy runner for training and evaluation."""

    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", *,
        distributed: bool = False,
    ):
        self.distributed = distributed
        if distributed:
            validate_rollout_settings(env.num_envs, train_cfg, log_dir)
        self.rank = dist.get_rank() if distributed else 0
        self.world_size = dist.get_world_size() if distributed else 1
        self.logger_type = train_cfg.get("logger", "tensorboard").lower()
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # resolve dimensions of observations
        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]
        num_critic_obs = extras["observations"].get("critic", obs).shape[1]
        policy_classes = {
            "ActorCritic": ActorCritic,
            "ActorCriticRecurrent": ActorCriticRecurrent,
            "HistoryActorCritic": HistoryActorCritic,
            "CTSActorCritic": CTSActorCritic,
            "PerceptiveCTSActorCritic": PerceptiveCTSActorCritic,
            "RoughActorCritic": RoughActorCritic,
        }
        policy_name = self.policy_cfg.pop("class_name")
        if policy_name not in policy_classes:
            raise ValueError(f"Unknown policy class {policy_name!r}. Available: {', '.join(policy_classes)}")
        actor_critic = policy_classes[policy_name](
            num_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # resolve dimension of rnd gated state
        if self.alg_cfg.get("rnd_cfg") is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for they key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if self.alg_cfg.get("symmetry_cfg") is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # init algorithm
        algorithm_name = self.alg_cfg.pop("class_name")
        if algorithm_name != "PPO":
            raise ValueError(f"Unknown algorithm {algorithm_name!r}. Available: PPO")
        rays = None
        if self.alg_cfg.get("cts_mirror_coef") or self.alg_cfg.get("cts_mirror_distill"):
            pattern = env.unwrapped.scene["height_scanner"].cfg.pattern_cfg
            rays, _ = pattern.func(pattern, "cpu")
        self.alg = PPO(actor_critic, device=self.device, distributed=self.distributed,
                       mirror_rays=rays, **self.alg_cfg)

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        if self.distributed:
            check_save_schedule(self.env, self.save_interval)
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.critic_obs_normalizer = EmpiricalNormalization(shape=[num_critic_obs], until=1.0e8).to(self.device)
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.critic_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
        # init storage and model
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_critic_obs],
            [self.env.num_actions],
        )

        if self.alg.cts:
            sim = self.env.unwrapped
            cmd = sim.command_manager.get_term("base_velocity")
            mask = teacher_mask(sim.scene.terrain.terrain_types, cmd.standing_envs, cmd.flat_envs,
                                self.cfg.get("seed", 42), self.rank)
            self.alg.storage.teacher_mask = mask
            self.alg.failures = torch.zeros_like(mask, dtype=torch.long)
            print(f"[CTS] rank={self.rank} teacher={mask.sum().item()} student={(~mask).sum().item()}")

        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [loco_rl.__file__]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.rank == 0 and self.log_dir is not None and self.writer is None:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            if self.logger_type == "neptune":
                from loco_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from loco_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        budget = getattr(self, "gait_budget", None)
        if not isinstance(budget, Budget):
            budget = None
        if self.alg.cts:
            cmd = self.env.unwrapped.command_manager.get_term("base_velocity")
            if hasattr(cmd, "window"):
                self.env.episode_length_buf[cmd.window.special] = 0
        if budget:
            budget.install()
        # start learning
        obs, extras = self.env.get_observations()
        critic_obs = extras["observations"].get("critic", obs)
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        initial_steps = self.tot_timesteps
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            if budget:
                if hasattr(budget, "warmup"):
                    cmd.increment = budget.increment(it)
                else:
                    cmd.ramp = ramp(it)
            start = time.time()
            if self.alg.cts:
                self.alg.failures.zero_()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions from policy
                    actions = self.alg.act(obs, critic_obs)
                    # Step environment
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))

                    if self.alg.cts:
                        self.alg.failures.add_(self.env.unwrapped.termination_manager.terminated)
                    # Move to the agent device
                    obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)

                    # Normalize observations
                    obs = self.obs_normalizer(obs)
                    # Extract critic observations and normalize
                    if "critic" in infos["observations"]:
                        critic_obs = self.critic_obs_normalizer(infos["observations"]["critic"].to(self.device))
                    else:
                        critic_obs = obs

                    # Process env step and store in buffer
                    self.alg.process_env_step(rewards, dones, infos)

                    # Intrinsic rewards (extracted here only for logging)!
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    if self.log_dir is not None:
                        # Book keeping
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)

            # Update policy
            mean_value_loss, mean_surrogate_loss, mean_entropy, mean_rnd_loss, mean_symmetry_loss, mean_value = self.alg.update()
            mean_velocity_loss = self.alg.mean_velocity_loss
            mean_swap_loss = self.alg.mean_swap_loss
            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            # Logging info and save checkpoint
            if self.log_dir is not None:
                if self.alg.cts:
                    from loco_rl.cts_metrics import diagnostics
                    steps = initial_steps + (it + 1 - start_iter) * self.num_steps_per_env * self.env.num_envs * self.world_size
                    cts_metrics = diagnostics(self.alg, self.env.unwrapped, self.distributed, steps)
                    if self.rank == 0:
                        for key, value in cts_metrics.items():
                            self.writer.add_scalar(key, value, it)
                # Copying locals() on rank zero chains previous metrics and rollout tensors.
                metrics = dict(
                    it=it, start_iter=start_iter, tot_iter=tot_iter,
                    num_learning_iterations=num_learning_iterations,
                    collection_time=collection_time, learn_time=learn_time,
                    ep_infos=ep_infos, rewbuffer=rewbuffer, lenbuffer=lenbuffer,
                    mean_value_loss=mean_value_loss, mean_surrogate_loss=mean_surrogate_loss,
                    mean_entropy=mean_entropy, mean_value=mean_value,
                    mean_velocity_loss=mean_velocity_loss, mean_swap_loss=mean_swap_loss,
                    mean_rnd_loss=mean_rnd_loss, mean_symmetry_loss=mean_symmetry_loss,
                )
                if self.alg.rnd:
                    metrics.update(erewbuffer=erewbuffer, irewbuffer=irewbuffer)
                if self.distributed:
                    metrics = gather_training_metrics(metrics)
                if self.rank == 0:
                    self.log(metrics)
                if budget:
                    reason = budget.decision(it, collection_time+learn_time,
                                             (mean_value_loss,mean_surrogate_loss,mean_entropy,mean_value),
                                             self.distributed)
                    if it % 250 == 0 or it == 15050 or reason or it+1 == tot_iter:
                        term = v2_term(self.env)
                        mat = self.env.unwrapped.event_manager.get_term_cfg("randomize_foot_physics_material").func
                        print(f"[V3] rank={self.rank} it={it} ramp={getattr(cmd, 'increment', cmd.ramp)} "
                              f"stops={cmd.transitions.tolist()} stairs={term.counts.tolist()} "
                              f"coverage={mat.coverage.tolist()} peak_bytes={torch.cuda.max_memory_allocated()}")
                    if reason:
                        if self.rank == 0:
                            (Path(self.log_dir)/"stop_reason.txt").write_text(f"{it} {reason}\n")
                        if reason == "nonfinite":
                            raise FloatingPointError("Nonfinite update, retaining previous checkpoint")
                        break  # all workers enter the final collective exactly once
                if it % self.save_interval == 0 and it + 1 < tot_iter:
                    self._save_iteration()

            # Clear episode infos
            ep_infos.clear()

            # Save code state
            if self.rank == 0 and self.log_dir is not None and it == start_iter:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        if self.distributed:
            assert_synchronized(self.alg.actor_critic)
        if self.log_dir is not None:
            self._save_iteration()
        if self.distributed:
            if self.writer is not None:
                self.writer.flush()
            dist.barrier()

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        steps_this_iteration = self.num_steps_per_env * self.env.num_envs * self.world_size
        self.tot_timesteps += steps_this_iteration
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                # Cumulative route statistics already include the previous resets.
                snapshots = key.startswith("Curriculum/lane/") and key.count("/") == 3
                for ep_info in (locs["ep_infos"][-1:] if snapshots else locs["ep_infos"]):
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.action_std.mean()
        fps = int(steps_this_iteration / iteration_time)

        # -- Losses
        self.writer.add_scalar("Loss/value_function", locs["mean_value_loss"], locs["it"])
        self.writer.add_scalar("Loss/surrogate", locs["mean_surrogate_loss"], locs["it"])
        self.writer.add_scalar("Loss/entropy", locs["mean_entropy"], locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        if self.alg.rnd:
            self.writer.add_scalar("Loss/rnd", locs["mean_rnd_loss"], locs["it"])
        if self.alg.symmetry:
            self.writer.add_scalar("Loss/symmetry", locs["mean_symmetry_loss"], locs["it"])
        if locs["mean_velocity_loss"] is not None:
            self.writer.add_scalar("Loss/velocity_estimation", locs["mean_velocity_loss"], locs["it"])
        if locs.get("mean_swap_loss") is not None:
            self.writer.add_scalar("Loss/swap", locs["mean_swap_loss"], locs["it"])
        self.writer.add_scalar("Loss/value", locs["mean_value"], locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        for i in range(self.env.num_actions):
            self.writer.add_scalar(f"Policy/action_std_{i}", self.alg.actor_critic.action_std[:, i].mean().item(), locs["it"])
        for i in range(self.env.num_actions):
            if self.alg.actor_critic.noise_std_type == "scalar":
                self.writer.add_scalar(f"Policy/model_std_{i}", self.alg.actor_critic.std[i].item(), locs["it"])
            elif self.alg.actor_critic.noise_std_type == "log":
                self.writer.add_scalar(f"Policy/model_std_{i}", torch.exp(self.alg.actor_critic.log_std[i]).item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'Learning rate:':>{pad}} {self.alg.learning_rate:.6f}\n"""
            )
            if locs["mean_velocity_loss"] is not None:
                log_string += f"""{'Velocity est. loss:':>{pad}} {locs['mean_velocity_loss']:.5f}\n"""
            if locs.get("mean_swap_loss") is not None:
                log_string += f"""{'Swap loss:':>{pad}} {locs['mean_swap_loss']:.4f}\n"""

            # -- For symmetry
            if self.alg.symmetry:
                log_string += f"""{'Symmetry loss:':>{pad}} {locs['mean_symmetry_loss']:.4f}\n"""

            log_string += f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""

            # -- For RND
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )

            log_string += f"""{'Mean total reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'Learning rate:':>{pad}} {self.alg.learning_rate:.6f}\n"""
            )
            if locs["mean_velocity_loss"] is not None:
                log_string += f"""{'Velocity est. loss:':>{pad}} {locs['mean_velocity_loss']:.5f}\n"""
            if locs.get("mean_swap_loss") is not None:
                log_string += f"""{'Swap loss:':>{pad}} {locs['mean_swap_loss']:.4f}\n"""
            # -- For symmetry
            if self.alg.symmetry:
                log_string += f"""{'Symmetry loss:':>{pad}} {locs['mean_symmetry_loss']:.4f}\n"""

            log_string += f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""

            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
            f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] - locs['start_iter'] + 1) * (
                               locs['start_iter'] + locs['num_learning_iterations'] - locs['it']):.1f}s\n"""
        )
        print(log_string)

    def _save_iteration(self):
        curriculum = collect_curriculum(self.env, self.distributed)
        if self.rank == 0:
            path = os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt")
            self.save(path, curriculum_state=curriculum)

    def save(self, path: str, infos=None, *, curriculum_state=None):
        if self.rank != 0:
            return
        if curriculum_state is None and v2_term(self.env) is not None:
            if self.distributed:
                raise RuntimeError("CTS v2 requires all ranks to collect curriculum state before saving")
            curriculum_state = collect_curriculum(self.env, False)
        # -- Save PPO model
        saved_dict = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        if curriculum_state is not None:
            saved_dict["curriculum_state"] = curriculum_state
        if getattr(self.alg.actor_critic, "is_cts", False):
            saved_dict["cts_norm"] = self.alg.actor_critic.latent_norm
            saved_dict["cts_steps"] = self.tot_timesteps
        if isinstance(self.alg.actor_critic, PerceptiveCTSActorCritic):
            net = self.alg.actor_critic
            saved_dict.update(
                v4_contract=net.v4_contract,
                v4_blind=net.blind,
                v4_scan_encoder=net.scan_encoder_type,
                v4_latent_dim=net.latent_dim,
                v4_grid_ordering=net.grid_ordering,
            )
        if self.alg.estimator_optimizer is not None:
            saved_dict["estimator_optimizer"] = self.alg.estimator_optimizer.state_dict()
        if self.distributed:
            saved_dict["distributed"] = {
                "world_size": self.world_size,
                "num_envs_per_rank": self.env.num_envs,
                "total_timesteps": self.tot_timesteps,
            }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["critic_obs_norm_state_dict"] = self.critic_obs_normalizer.state_dict()
        if vars(self).get("gait_budget"):
            temporary = str(path)+".partial"
            torch.save(saved_dict, temporary)
            os.replace(temporary,path)
        else:
            torch.save(saved_dict, path)

        # Upload model to external logging service
        if self.logger_type in ["neptune"]:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, pretrained: bool = False, *, reset_curriculum=False):
        loaded_dict = torch.load(path, map_location=self.device if self.distributed else None, weights_only=False)
        if getattr(self.alg.actor_critic, "is_cts", False):
            if self.alg.actor_critic.latent_norm != loaded_dict["cts_norm"]:
                raise ValueError("Checkpoint and policy latent normalization differ")
            self.tot_timesteps = loaded_dict.get("cts_steps", 0)
        if isinstance(self.alg.actor_critic, PerceptiveCTSActorCritic):
            net = self.alg.actor_critic
            expected = {
                "v4_contract": net.v4_contract,
                "v4_blind": net.blind,
                "v4_scan_encoder": net.scan_encoder_type,
                "v4_latent_dim": net.latent_dim,
                "v4_grid_ordering": net.grid_ordering,
            }
            for key, value in expected.items():
                if loaded_dict.get(key) != value:
                    raise ValueError(
                        f"Incompatible V4 checkpoint {key}: saved={loaded_dict.get(key)!r} != expected={value!r}"
                    )
        # Playback loads only model weights and may use a smaller fixed terrain.
        if self.log_dir is not None or load_optimizer or reset_curriculum:
            state = loaded_dict.get("curriculum_state")
            term = v2_term(self.env)
            if term and term.v2_signature.get("kind") == "gait_v3":
                from loco_rl.curriculum_checkpoint import migrate_gait
                state = migrate_gait(state, term.v2_signature, Path(path).parent/"params/env.yaml",
                                     loaded_dict["iter"])
            restore_curriculum(self.env, state, self.distributed, reset_curriculum)
        # -- Load PPO model
        if not pretrained:
            self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        else:
            # only load weights for actor
            model_state_dict = {
                k.replace("actor.", ""): v for k, v in loaded_dict["model_state_dict"].items() if k.startswith("actor")
            }
            self.alg.actor_critic.actor.load_state_dict(model_state_dict)
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
            self.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_norm_state_dict"])
        # -- Load optimizer if used
        if load_optimizer and not pretrained:
            # -- PPO
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            if self.alg.estimator_optimizer is not None:
                self.alg.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- Load current learning iteration
        if pretrained:
            self.alg.actor_critic.reset_init_std()
        else:
            self.current_learning_iteration = loaded_dict["iter"] + 1
            if load_optimizer:
                self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            if self.distributed:
                self.tot_timesteps = loaded_dict.get("distributed", {}).get("total_timesteps", 0)
        if self.distributed:
            assert_synchronized(self.alg.actor_critic)
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        policy = self.alg.actor_critic.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.actor_critic.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def get_inference_encoder(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        if hasattr(self.alg.actor_critic, 'act_encoder_inference') and callable(getattr(self.alg.actor_critic, 'act_encoder_inference')):
            encoder = self.alg.actor_critic.act_encoder_inference
            if self.cfg["empirical_normalization"]:
                if device is not None:
                    self.obs_normalizer.to(device)
                encoder = lambda x: self.alg.actor_critic.act_encoder_inference(self.obs_normalizer(x))  # noqa: E731
            return encoder
        else:
            return None

    def get_inference_backbone(self, device=None):
        self.eval_mode()
        if device is not None:
            self.alg.actor_critic.to(device)
        if hasattr(self.alg.actor_critic, 'act_backbone_inference') and callable(getattr(self.alg.actor_critic, 'act_backbone_inference')):
            backbone = self.alg.actor_critic.act_backbone_inference
            if self.cfg["empirical_normalization"]:
                if device is not None:
                    self.obs_normalizer.to(device)
                backbone = lambda x, y: self.alg.actor_critic.act_backbone_inference(self.obs_normalizer(x), y)  # noqa: E731
            return backbone
        else:
            return None

    def get_backbone_weights(self):
        return self.alg.actor_critic.actor.state_dict()

    def train_mode(self):
        # -- PPO
        self.alg.actor_critic.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.critic_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.actor_critic.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.critic_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)
