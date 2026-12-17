"""Adapt Isaac Lab history observations to the flat policy input."""

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper


class AS2WVecEnvWrapper(RslRlVecEnvWrapper):
    def __init__(self, env):
        super().__init__(env)
        policy_shape = self.unwrapped.observation_manager.group_obs_dim["policy"]
        self.has_history = len(policy_shape) == 2
        if self.has_history:
            self.num_obs = policy_shape[0] * policy_shape[1]

    def _policy_input(self, obs, extras):
        if self.has_history:
            # Isaac Lab stores frames oldest first. The encoder takes newest first.
            obs = obs.flip(1).flatten(start_dim=1)
            extras["observations"] = {**extras["observations"], "policy": obs}
        return obs

    def get_observations(self):
        obs, extras = super().get_observations()
        return self._policy_input(obs, extras), extras

    def reset(self):
        obs, extras = super().reset()
        return self._policy_input(obs, extras), extras

    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)
        return self._policy_input(obs, extras), rewards, dones, extras
