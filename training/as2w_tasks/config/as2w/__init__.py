import gymnasium as gym
from . import locomotion_env_cfg
from .agents import rsl_rl_ppo_cfg
for name, env_class in [("AS2W-Flat-v0", locomotion_env_cfg.LocomotionEnvCfg),
                        ("AS2W-Flat-Play-v0", locomotion_env_cfg.LocomotionPlayEnvCfg)]:
    gym.register(id=name, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": env_class,
                         "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.LocomotionPPORunnerCfg})
