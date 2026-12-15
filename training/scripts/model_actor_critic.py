"""Compatibility import for callers using the former actor-only constructor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loco_rl.modules import ActorCritic as TrainingActorCritic
from loco_rl.utils import resolve_nn_activation


class ActorCritic(TrainingActorCritic):
    def __init__(self, num_actor_obs, num_actions, actor_hidden_dims=(256, 256, 256),
                 activation="elu", init_noise_std=1.0, noise_std_type="scalar", **kwargs):
        super().__init__(num_actor_obs, num_actor_obs, num_actions,
                         actor_hidden_dims=actor_hidden_dims, activation=activation,
                         init_noise_std=init_noise_std, noise_std_type=noise_std_type, **kwargs)
        del self.critic
