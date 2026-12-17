from __future__ import annotations
import torch
import torch.nn as nn
from torch.distributions import Normal
from loco_rl.utils import resolve_nn_activation


def build_mlp(input_size, hidden_dims, output_size, activation):
    """Shared layer order for training and exporting existing PPO checkpoints."""
    layers = []
    for width in hidden_dims:
        layers.extend([nn.Linear(input_size, width), resolve_nn_activation(activation)])
        input_size = width
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        self.actor = build_mlp(num_actor_obs, actor_hidden_dims, num_actions, activation)
        self.critic = build_mlp(num_critic_obs, critic_hidden_dims, 1, activation)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.init_noise_std = init_noise_std
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        # compute mean
        mean = self._actor_mean(observations)
        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
            std = torch.clamp(std, min=1e-6, max=5.0)
        elif self.noise_std_type == "log":
            log_std = torch.clamp(self.log_std, min=-10.0, max=2.0)
            std = torch.exp(log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        # create distribution
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def _actor_mean(self, observations):
        return self.actor(observations)

    def act_inference(self, observations):
        return self._actor_mean(observations)

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value

    def reset_init_std(self):
        if self.noise_std_type == "scalar":
            self.std.data = self.init_noise_std * torch.ones_like(self.std.data)
        elif self.noise_std_type == "log":
            self.log_std.data = torch.log(self.init_noise_std * torch.ones_like(self.log_std.data))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

    def get_actor_critic_obs_from_obs_dict(self, obs_dict):
        actor_obs = obs_dict["policy"]
        critic_obs = obs_dict.get("critic", actor_obs)
        return actor_obs, critic_obs
