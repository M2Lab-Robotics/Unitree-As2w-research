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
