# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import warnings

from loco_rl.distributed import average_gradients, broadcast_module, global_standardize, require_initialized
from loco_rl.modules import ActorCritic
from loco_rl.modules.cts_actor_critic import CTSActorCritic
from loco_rl.modules.rnd import RandomNetworkDistillation
from loco_rl.storage import RolloutStorage
from loco_rl.utils import string_to_callable


def _isfinite(*tensors):
    return all(torch.isfinite(t).all() for t in tensors)


class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    actor_critic: ActorCritic
    """The actor critic module."""

    def __init__(
        self,
        actor_critic,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        clip_value_min: float | None = None,
        clip_value_max: float | None = None,
        *,
        distributed: bool = False,
        cts_mirror_coef=0.0,
        cts_mirror_distill=False,
        mirror_rays=None,
    ):
        self.distributed = distributed
        if distributed:
            require_initialized()
            if actor_critic.is_recurrent or rnd_cfg is not None or symmetry_cfg is not None:
                raise ValueError("Distributed AS2W PPO supports feedforward policies without RND/symmetry")
        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

        # RND components
        if rnd_cfg is not None:
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_cfg.get("learning_rate", 1e-3))
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                warnings.warn("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        if self.distributed:
            broadcast_module(self.actor_critic)
        # Create optimizer
        self.cts = bool(getattr(self.actor_critic, "is_cts", False))
        self.mirror = None
        self.cts_mirror_coef = cts_mirror_coef
        self.cts_mirror_distill = cts_mirror_distill
        if cts_mirror_coef or cts_mirror_distill:
            from loco_rl.cts_mirror import Mirror
            if not self.cts or cts_mirror_coef < 0 or mirror_rays is None:
                raise ValueError("CTS mirror requires CTS and scanner coordinates")
            self.mirror = Mirror(mirror_rays, device)
            self.mirror_stats = torch.zeros(2, 3, device=device)
        if self.cts and self.symmetry:
            raise ValueError("CTS requires unaugmented role-aligned samples")
        self.estimator_optimizer = None
        self.mean_swap_loss = None
        if hasattr(self.actor_critic, "estimator_modules"):
            self.estimator = self.actor_critic.estimator_modules()
            self.estimator_optimizer = optim.Adam(self.estimator.parameters(), lr=1e-3)
            excluded = set(self.estimator.parameters())
            self.policy_parameters = [p for p in self.actor_critic.parameters() if p not in excluded]
        else:
            self.policy_parameters = list(self.actor_critic.parameters())
        self.optimizer = optim.Adam(self.policy_parameters, lr=learning_rate)
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

        self.clip_value_min = clip_value_min
        self.clip_value_max = clip_value_max

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = RolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            rnd_state_shape,
            self.device,
        )

    def test_mode(self):
        self.actor_critic.test()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        inputs = (obs, critic_obs, self.storage.teacher_mask) if self.cts else obs
        self.transition.actions = self.actor_critic.act(inputs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Obtain curiosity gates / observations from infos
            rnd_state = infos["observations"]["rnd_state"]
            # Compute the intrinsic rewards
            # note: rnd_state is the gated_state after normalization if normalization is used
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards
            # Record the curiosity gates
            self.transition.rnd_state = rnd_state.clone()

        # Bootstrapping on time outs
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        if self.estimator_optimizer is not None and not self.cts:
            state_dim = getattr(self.actor_critic, "target_state_size", 60)
            self.last_next_state = infos["observations"]["critic"][:, :state_dim].to(self.device).clone()
        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs):
        # compute value for the last step
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        normalize_rollout = not self.normalize_advantage_per_mini_batch
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=normalize_rollout and not self.distributed
        )
        if self.distributed and normalize_rollout:
            self.storage.advantages.copy_(global_standardize(self.storage.advantages))

    def mirror_loss(self, history, critic, mask, mean):
        other = self.actor_critic._actor_mean((self.mirror(history), self.mirror(critic), mask))
        error = (other - self.mirror(mean)).square()
        with torch.no_grad():
            per_row = torch.stack((error[:, :12].mean(1), error[:, 12:].mean(1),
                                   torch.ones_like(error[:, 0])), 1)
            self.mirror_stats += torch.stack((mask, ~mask)).float() @ per_row
        return error.mean()

    def _fit_student(self):
        # Both observations are captured before step(), including on terminal transitions.
        history = self.storage.observations
        critic = self.storage.privileged_observations
        if self.actor_critic.distill_scope == "student_only":
            history = history[:, ~self.storage.teacher_mask]
            critic = critic[:, ~self.storage.teacher_mask]
        history, critic = history.flatten(0, 1), critic.flatten(0, 1)
        self.optimizer.zero_grad(set_to_none=True)
        permutation = torch.randperm(len(history), device=self.device)
        for idx in permutation.tensor_split(self.num_mini_batches):
            h, c = history[idx], critic[idx]
            if self.cts_mirror_distill:
                h = torch.cat((h, self.mirror(h)))
                c = torch.cat((c, self.mirror(c)))
            with torch.no_grad():
                target = self.actor_critic.teacher_code(c)
            loss = nn.functional.mse_loss(self.estimator(h), target)
            self.estimator_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.distributed:
                average_gradients(self.estimator)
            nn.utils.clip_grad_norm_(self.estimator.parameters(), 10.0, error_if_nonfinite=True)
            self.estimator_optimizer.step()
        self.estimator_optimizer.zero_grad(set_to_none=True)

    def _fit_estimator(self):
        # Rollouts are time-major. Never pair the last frame of an episode with a reset.
        storage = self.storage
        history = storage.observations.flatten(0, 1)
        state_dim = getattr(self.actor_critic, "target_state_size", 60)
        states = torch.cat((storage.privileged_observations[1:, :, :state_dim],
                            self.last_next_state.unsqueeze(0))).flatten(0, 1)
        valid = (~storage.dones.flatten().bool()).nonzero().flatten()
        total = history.new_zeros(2)
        # Fixed collective count on both ranks, even when their reset counts differ.
        for indices in torch.tensor_split(valid[torch.randperm(valid.numel(), device=self.device)],
                                          self.num_mini_batches):
            self.estimator_optimizer.zero_grad(set_to_none=True)
            if indices.numel():
                losses = torch.stack(self.actor_critic.estimator_losses(history[indices], states[indices]))
                losses.sum().backward()
                total += losses.detach()
            if self.distributed:
                average_gradients(self.estimator)
            nn.utils.clip_grad_norm_(self.estimator.parameters(), 10.0)
            self.estimator_optimizer.step()
        self.estimator_optimizer.zero_grad(set_to_none=True)
        self.mean_velocity_loss, self.mean_swap_loss = (total / self.num_mini_batches).tolist()

    def update(self):  # noqa: C901
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None
        mean_value = 0
        velocity_loss_fn = getattr(self.actor_critic, "velocity_estimation_loss", None)
        self.mean_velocity_loss = 0.0 if velocity_loss_fn is not None else None

        if self.mirror is not None:
            self.mirror_stats.zero_()
        if self.cts:
            self.role_stats = torch.zeros(2, 3, device=self.device)
        # generator for mini batches
        if self.actor_critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # iterate over batches
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
            *roles,
        ) in generator:

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    if self.distributed:
                        advantages_batch = global_standardize(advantages_batch)
                    else:
                        advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], is_critic=False
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], is_critic=True
                )
                # compute number of augmentations per sample
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the actor_critic with the new parameters
            # -- actor
            inputs = (obs_batch, critic_obs_batch, roles[0]) if self.cts else obs_batch
            self.actor_critic.act(inputs, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.actor_critic.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )

            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.actor_critic.action_mean[:original_batch_size]
            sigma_batch = self.actor_critic.action_std[:original_batch_size]
            entropy_batch = self.actor_critic.entropy[:original_batch_size]

            kl = None
            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.no_grad():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if self.distributed:
                        dist.all_reduce(kl_mean)
                        kl_mean /= dist.get_world_size()

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            # ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))

            log_ratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            log_ratio = torch.clamp(log_ratio, -20.0, 20.0)
            ratio = torch.exp(log_ratio)
            if self.cts:
                with torch.no_grad():
                    groups = torch.stack((roles[0], ~roles[0])).float()
                    clipped = (ratio - 1).abs() > self.clip_param
                    self.role_stats[:, 0] += groups.sum(-1)
                    self.role_stats[:, 1] += (groups * clipped).sum(-1)
                    if kl is not None:
                        self.role_stats[:, 2] += (groups * kl).sum(-1)

            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # 1. Absolute Value Clipping (Pre-processing)
            # Handle the raw data first to ensure no value explodes to e+30.
            if self.clip_value_min is not None and self.clip_value_max is not None:
                # Clamp the ground truth returns
                returns_batch = torch.clamp(returns_batch, self.clip_value_min, self.clip_value_max)
                # Clamp the old value predictions
                target_values_batch = torch.clamp(target_values_batch, self.clip_value_min, self.clip_value_max)
                # Clamp the current network predictions
                value_batch = torch.clamp(value_batch, self.clip_value_min, self.clip_value_max)

            # 2. Loss Calculation
            if self.use_clipped_value_loss:
                # Standard PPO relative clipping
                # We don't need extra absolute clamping here because inputs are already safe.
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # if value_loss > 10.0:
            #     print("[WARN] Skip batch: large value loss =", value_loss.item())
            #     self.optimizer.zero_grad(set_to_none=True)
            #     continue

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            if velocity_loss_fn is not None:
                velocity_loss = velocity_loss_fn(obs_batch, critic_obs_batch)
                loss += velocity_loss
                self.mean_velocity_loss += velocity_loss.item()

            # # 最终检测
            # if not _isfinite(loss):
            #     print("[WARN] Skip batch: non-finite loss")
            #     self.optimizer.zero_grad(set_to_none=True)
            #     continue

            # Symmetry loss
            if self.cts_mirror_coef:
                loss = loss + self.cts_mirror_coef * self.mirror_loss(obs_batch, critic_obs_batch, roles[0], mu_batch)
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], is_critic=False
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.actor_critic.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], is_critic=False
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch)
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding.detach())

            # Gradient step
            # -- For PPO
            self.optimizer.zero_grad()
            loss.backward()
            if self.distributed:
                average_gradients(self.policy_parameters)
            nn.utils.clip_grad_norm_(self.policy_parameters, self.max_grad_norm)
            self.optimizer.step()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

            mean_value += value_batch.mean().item()

        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if self.mean_velocity_loss is not None:
            self.mean_velocity_loss /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        mean_value /= num_updates
        if self.cts:
            self._fit_student()
        elif self.estimator_optimizer is not None:
            self._fit_estimator()
        # -- Clear the storage
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_entropy, mean_rnd_loss, mean_symmetry_loss, mean_value
