import gymnasium as gym
from . import all_terrain_cfg, rough_cfg, stable_cfg
from . import locomotion_env_cfg
from .agents import rsl_rl_ppo_cfg

for name, env_class, agent_class in [
    ("AS2W-AllTerrain-CTS-v0", all_terrain_cfg.AllTerrainEnvCfg, rsl_rl_ppo_cfg.AllTerrainCTSRunnerCfg),
    ("AS2W-AllTerrain-CTS-Play-v0", all_terrain_cfg.AllTerrainPlayEnvCfg, rsl_rl_ppo_cfg.AllTerrainCTSRunnerCfg),
    ("AS2W-AllTerrain-HIM-v0", all_terrain_cfg.AllTerrainEnvCfg, rsl_rl_ppo_cfg.AllTerrainRunnerCfg),
    ("AS2W-AllTerrain-HIM-Play-v0", all_terrain_cfg.AllTerrainPlayEnvCfg, rsl_rl_ppo_cfg.AllTerrainRunnerCfg),
    ("AS2W-Stable-HIM-v0", stable_cfg.StableEnvCfg, rsl_rl_ppo_cfg.RoughRunnerCfg),
    ("AS2W-Stable-HIM-Play-v0", stable_cfg.StablePlayEnvCfg, rsl_rl_ppo_cfg.RoughRunnerCfg),
    ("AS2W-Stable-MLP-v0", stable_cfg.StableMlpEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Stable-MLP-Play-v0", stable_cfg.StableMlpPlayEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Rough-MLP-v0", rough_cfg.RoughMlpEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Rough-MLP-Play-v0", rough_cfg.RoughMlpPlayEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Rough-HIM-v0", rough_cfg.RoughEnvCfg, rsl_rl_ppo_cfg.RoughRunnerCfg),
    ("AS2W-Rough-HIM-Play-v0", rough_cfg.RoughPlayEnvCfg, rsl_rl_ppo_cfg.RoughRunnerCfg),
    ("AS2W-Flat-v0", locomotion_env_cfg.LocomotionEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Flat-Play-v0", locomotion_env_cfg.LocomotionPlayEnvCfg, rsl_rl_ppo_cfg.LocomotionPPORunnerCfg),
    ("AS2W-Flat-HIM-v0", locomotion_env_cfg.HistoryLocomotionEnvCfg, rsl_rl_ppo_cfg.HistoryLocomotionPPORunnerCfg),
    ("AS2W-Flat-HIM-Play-v0", locomotion_env_cfg.HistoryLocomotionPlayEnvCfg, rsl_rl_ppo_cfg.HistoryLocomotionPPORunnerCfg),
    ("AS2W-Stairs-HIM-v0", locomotion_env_cfg.StairsHistoryLocomotionEnvCfg,
     rsl_rl_ppo_cfg.StairsHistoryLocomotionPPORunnerCfg),
    ("AS2W-Stairs-HIM-Play-v0", locomotion_env_cfg.StairsHistoryLocomotionPlayEnvCfg,
     rsl_rl_ppo_cfg.StairsHistoryLocomotionPPORunnerCfg),
    ("AS2W-Step-HIM-v0", locomotion_env_cfg.SingleStepHistoryLocomotionEnvCfg,
     rsl_rl_ppo_cfg.SingleStepHistoryLocomotionPPORunnerCfg),
    ("AS2W-Step-HIM-Play-v0", locomotion_env_cfg.SingleStepHistoryLocomotionPlayEnvCfg,
     rsl_rl_ppo_cfg.SingleStepHistoryLocomotionPPORunnerCfg),
]:
    gym.register(id=name, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": env_class,
                         "rsl_rl_cfg_entry_point": agent_class})
