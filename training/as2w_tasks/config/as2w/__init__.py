"""Lazy Isaac Lab registrations, with v2 as the active research track."""
import gymnasium as gym

from .legacy_tasks import LEGACY_TASKS

STEP_TASKS = {
    "AS2W-CTS-V4-Blind-v0": ("gait_v4_cfg:GaitV4EnvCfg", "GaitV4BlindRunnerCfg"),
    "AS2W-CTS-V4-Blind-Play-v0": ("gait_v4_cfg:GaitV4PlayEnvCfg", "GaitV4BlindRunnerCfg"),
    "AS2W-CTS-V4-Perceptive-v0": ("gait_v4_cfg:GaitV4EnvCfg", "GaitV4PerceptiveRunnerCfg"),
    "AS2W-CTS-V4-Perceptive-Play-v0": ("gait_v4_cfg:GaitV4PlayEnvCfg", "GaitV4PerceptiveRunnerCfg"),
    "AS2W-CTS-V3-1-Gait-v0": ("gait_v3_1_cfg:GaitV31EnvCfg", "GaitV31RunnerCfg"),
    "AS2W-CTS-V3-1-Gait-Play-v0": ("gait_v3_1_cfg:GaitV31PlayEnvCfg", "GaitV31RunnerCfg"),
    "AS2W-CTS-V3-Gait-v0": ("gait_v3_cfg:GaitV3EnvCfg", "GaitV3RunnerCfg"),
    "AS2W-CTS-V3-Gait-Play-v0": ("gait_v3_cfg:GaitV3PlayEnvCfg", "GaitV3RunnerCfg"),
    "AS2W-CTS-V2-Step-A0-v0": ("step_v2_cfg:StepA0Cfg", "StepA0RunnerCfg"),
    "AS2W-CTS-V2-Step-A1-v0": ("step_v2_cfg:StepA1Cfg", "StepA1RunnerCfg"),
    "AS2W-CTS-V2-Step-Play-v0": ("step_v2_cfg:StepPlayCfg", "StepA0RunnerCfg"),
    "AS2W-CTS-V2-Gait-v0": ("gait_v2_cfg:GaitV2EnvCfg", "GaitV2RunnerCfg"),
    "AS2W-CTS-V2-Gait-Play-v0": ("gait_v2_cfg:GaitV2PlayEnvCfg", "GaitV2RunnerCfg"),
}

for name, (config, runner) in {**LEGACY_TASKS, **STEP_TASKS}.items():
    gym.register(
        id=name,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{config}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:{runner}",
        },
    )
