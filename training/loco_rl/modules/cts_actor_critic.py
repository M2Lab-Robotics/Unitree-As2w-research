"""Concurrent teacher/student policy for the AS2W six-frame observation contract."""
import random

import torch
from torch import nn
from torch.nn import functional as F

from loco_rl.modules.actor_critic import ActorCritic, build_mlp


def teacher_mask(columns, standing, flat, seed, rank=0):
    """Allocate a quarter of each role to students, then apportion within columns."""
    rng = random.Random(seed)
    strata = [{}, {}, {}]
    roles = torch.where(standing, 0, torch.where(flat, 1, 2))
    for i, (role, col) in enumerate(zip(roles.tolist(), columns.tolist())):
        strata[role].setdefault(col, []).append(i)
    mask = torch.ones(len(columns), dtype=torch.bool)
    # Alternate equal remainders across ranks (614 flat-moving and 1126 complex).
    counts = [sum(map(len, group.values())) for group in strata]
    quotas = [n // 4 for n in counts]
    order = sorted(range(3), key=lambda i: (counts[i] % 4, i if rank % 2 == 0 else -i), reverse=True)
    for role in order[:round(len(columns) / 4) - sum(quotas)]:
        quotas[role] += 1
    for group, quota, count in zip(strata, quotas, counts):
        if not count:
            continue
        buckets = list(group.values())
        rng.shuffle(buckets)
        buckets.sort(key=lambda b: len(b) * quota % count, reverse=True)
        extra = quota - sum(len(b) * quota // count for b in buckets)
        for j, bucket in enumerate(buckets):
            n = len(bucket) * quota // count + int(j < extra)
            mask[rng.sample(bucket, n)] = False
    return mask.to(columns.device)


class CTSActorCritic(ActorCritic):
    is_cts = True

    def __init__(self, num_actor_obs, num_critic_obs, num_actions, *, activation="elu",
                 teacher_obs_mode="privileged", latent_norm="l2", distill_scope="all", **kwargs):
        if (num_actor_obs, num_critic_obs, num_actions) != (342, 255, 16):
            raise ValueError("CTS requires 6x57 history, 255 critic features and 16 actions")
        if teacher_obs_mode not in ("privileged", "full") or distill_scope not in ("all", "student_only"):
            raise ValueError("Invalid CTS observation mode or distillation scope")
        super().__init__(89, 255, 16, activation=activation, **kwargs)
        self.distill_scope = distill_scope
        self.teacher_start = 57 if teacher_obs_mode == "privileged" else 0
        self.teacher_encoder = build_mlp(255 - self.teacher_start, (256, 128), 32, activation)
        self.student_encoder = build_mlp(342, (256, 128), 32, activation)
        for encoder in (self.teacher_encoder, self.student_encoder):
            if latent_norm == "l2":
                encoder.append(L2Norm())
            elif latent_norm == "layernorm":
                encoder.append(nn.LayerNorm(32))
            elif latent_norm != "none":
                raise ValueError("Unknown CTS latent normalization")
        self.latent_norm = latent_norm

    def estimator_modules(self):
        return self.student_encoder

    def teacher_code(self, critic):
        return self.teacher_encoder(critic[..., self.teacher_start:])

    def _actor_mean(self, observations):
        if isinstance(observations, tuple):
            history, critic, mask = observations
            z = torch.where(mask[:, None], self.teacher_code(critic), self.student_encoder(history).detach())
        else:
            history = observations
            z = self.student_encoder(history)
        return self.actor(torch.cat((history[..., :57], z), dim=-1))

    def forward(self, history):
        return self.act_inference(history)


class L2Norm(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1, eps=1e-6)
