from deploy.common.config import load_config
CONFIG = load_config()
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

_POLICY_CFG = RslRlPpoActorCriticCfg(
    actor_hidden_dims=CONFIG["actor_hidden_dims"],
    critic_hidden_dims=[512, 256, 128],
    activation=CONFIG["activation"],
    init_noise_std=1.0,
)


@configclass
class LocomotionPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 80000
    save_interval = 500
    empirical_normalization = False
    policy = _POLICY_CFG
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    experiment_name = "as2w_flat"
    logger = "tensorboard"
    wandb_project = "AS2W"


@configclass
class HistoryLocomotionPPORunnerCfg(LocomotionPPORunnerCfg):
    policy = _POLICY_CFG.replace(class_name="HistoryActorCritic")
    experiment_name = "v2_flat_him"


@configclass
class StairsHistoryLocomotionPPORunnerCfg(HistoryLocomotionPPORunnerCfg):
    experiment_name = "him-stairs"


@configclass
class SingleStepHistoryLocomotionPPORunnerCfg(HistoryLocomotionPPORunnerCfg):
    experiment_name = "him-step"


@configclass
class RoughRunnerCfg(LocomotionPPORunnerCfg):
    policy = _POLICY_CFG.replace(class_name="RoughActorCritic")
    experiment_name = "him-rough"


@configclass
class AllTerrainRunnerCfg(RoughRunnerCfg):
    experiment_name = "him-allterrain"
    max_iterations = 4000
    save_interval = 250
    algorithm = LocomotionPPORunnerCfg().algorithm.replace(learning_rate=0.0005, entropy_coef=0.005)


@configclass
class CTSPolicyCfg(RslRlPpoActorCriticCfg):
    teacher_obs_mode: str = "privileged"
    latent_norm: str = "l2"
    distill_scope: str = "all"


@configclass
class AllTerrainCTSRunnerCfg(AllTerrainRunnerCfg):
    policy = CTSPolicyCfg(**_POLICY_CFG.replace(class_name="CTSActorCritic").to_dict())
    experiment_name = "cts-vanilla"
    max_iterations = 6000
    save_interval = 100
