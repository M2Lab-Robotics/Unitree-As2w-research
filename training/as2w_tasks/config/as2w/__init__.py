import gymnasium as gym
from . import locomotion_env_cfg
from .agents import rsl_rl_ppo_cfg

for name, env_class, agent_class in [
    ("AS2W-Flat-v0", locomotion_env_cfg.LocomotionEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Flat-Play-v0", locomotion_env_cfg.LocomotionPlayEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Flat-HIM-v0", locomotion_env_cfg.HistoryLocomotionEnvCfg, rsl_rl_ppo_cfg.HistoryLocomotionPPORunnerCfg),
    ("AS2W-Flat-HIM-Play-v0", locomotion_env_cfg.HistoryLocomotionPlayEnvCfg, rsl_rl_ppo_cfg.HistoryLocomotionPPORunnerCfg),
    ("AS2W-Stairs-HIM-v0", locomotion_env_cfg.StairsHistoryLocomotionEnvCfg,
     rsl_rl_ppo_cfg.StairsHistoryLocomotionPPORunnerCfg),
    ("AS2W-Stairs-HIM-Play-v0", locomotion_env_cfg.StairsHistoryLocomotionPlayEnvCfg,
     rsl_rl_ppo_cfg.StairsHistoryLocomotionPPORunnerCfg),
]:
    gym.register(id=name, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": env_class,
                         "rsl_rl_cfg_entry_point": agent_class})
