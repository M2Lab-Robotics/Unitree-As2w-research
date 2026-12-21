"""AS2W actor with a HIMLoco-style velocity and latent encoder."""

import torch
from torch.nn import functional as F

from deploy.common.config import HISTORY_FRAMES
from loco_rl.modules.actor_critic import ActorCritic, build_mlp


class HistoryActorCritic(ActorCritic):
    frame_size = 57
    input_size = HISTORY_FRAMES * frame_size
    velocity_size = 3
    latent_size = 16

    def __init__(self, num_actor_obs, num_critic_obs, num_actions, *, activation="elu", **kwargs):
        if (num_actor_obs, num_critic_obs) != (self.input_size, self.frame_size + self.velocity_size):
            raise ValueError("History actor expects six AS2W frames and critic expects one frame plus velocity")
        super().__init__(
            self.frame_size + self.velocity_size + self.latent_size,
            num_critic_obs,
            num_actions,
            activation=activation,
            **kwargs,
        )
        self.encoder = build_mlp(
            self.input_size, (128, 64), self.velocity_size + self.latent_size, activation,
        )

    def _actor_mean(self, observations):
        encoded = self.encoder(observations)
        velocity = encoded[..., :self.velocity_size]
        latent = F.normalize(encoded[..., self.velocity_size:], dim=-1)
        return self.actor(torch.cat((observations[..., :self.frame_size], velocity, latent), dim=-1))

    def forward(self, observations):
        return self.act_inference(observations)

    def velocity_estimation_loss(self, observations, critic_observations):
        velocity = self.encoder(observations)[..., :self.velocity_size]
        return F.mse_loss(velocity, critic_observations[..., -self.velocity_size:])


@torch.no_grad()
def balanced_targets(scores):
    """Balance prototype occupancy over valid transitions of a local mini-batch."""
    q = (scores / 0.05).softmax(dim=1)
    for _ in range(3):
        q = F.normalize(q, p=1, dim=0)
        q = F.normalize(q, p=1, dim=1)
    return q


class RoughActorCritic(ActorCritic):
    """Blind actor with an independently optimized history estimator."""

    frame_size = 57
    velocity_size = 3
    target_state_size = frame_size + velocity_size

    def __init__(self, num_actor_obs, num_critic_obs, num_actions, *, activation="elu", **kwargs):
        if num_actor_obs != HISTORY_FRAMES * self.frame_size or num_critic_obs <= self.target_state_size:
            raise ValueError("Expected AS2W history and privileged rough-terrain critic")
        super().__init__(76, num_critic_obs, num_actions, activation=activation, **kwargs)
        self.encoder = build_mlp(num_actor_obs, (128, 64), 19, activation)
        self.target = build_mlp(self.frame_size, (128, 64), 16, activation)
        self.prototypes = torch.nn.Linear(16, 32, bias=False)

    def estimator_modules(self):
        return torch.nn.ModuleList([self.encoder, self.target, self.prototypes])

    def _actor_mean(self, observations):
        with torch.no_grad():
            code = self.encoder(observations)
            latent = F.normalize(code[..., self.velocity_size:], dim=-1)
        return self.actor(torch.cat((observations[..., :self.frame_size], code[..., :self.velocity_size], latent), dim=-1))

    def forward(self, observations):
        return self._actor_mean(observations)

    def estimator_losses(self, history, next_state):
        code = self.encoder(history)
        velocity = F.mse_loss(code[:, :self.velocity_size], next_state[:, self.frame_size:self.target_state_size])
        weights = F.normalize(self.prototypes.weight, dim=1)
        source = F.linear(F.normalize(code[:, self.velocity_size:], dim=1), weights)
        target = F.linear(F.normalize(self.target(next_state[:, :self.frame_size]), dim=1), weights)
        swap = (F.cross_entropy(source / 0.2, balanced_targets(target))
                + F.cross_entropy(target / 0.2, balanced_targets(source))) * 0.5
        return velocity, swap
