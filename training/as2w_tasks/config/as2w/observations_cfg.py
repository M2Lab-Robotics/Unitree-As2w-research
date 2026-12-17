"""Policy and critic inputs in the order used by AS2W deployment."""

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import as2w_tasks.mdp as mdp
from deploy.common.config import HISTORY_FRAMES
from .robot_config import DEPLOY_CFG, JOINT_NAMES, WHEEL_JOINT_NAMES


@configclass
class ObservationsCfg:
    # 57 inputs, no history: shared with the in-repository sim2sim / sim2real runtime.
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=DEPLOY_CFG["ang_vel_scale"],
                                    noise=Unoise(n_min=-0.2, n_max=0.2))
        gravity_vec = ObservationTermCfg(func=mdp.projected_gravity,
                                        noise=Unoise(n_min=-0.05, n_max=0.05))
        commands = ObservationTermCfg(func=mdp.generated_commands,
                                      params={"command_name": "base_velocity"}, scale=tuple(DEPLOY_CFG["commands_scale"]))
        dof_pos = ObservationTermCfg(func=mdp.joint_pos_rel_without_wheel, scale=DEPLOY_CFG["dof_pos_scale"],
                                     noise=Unoise(n_min=-0.01, n_max=0.01), params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True),
            "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)})
        dof_vel = ObservationTermCfg(func=mdp.joint_vel_rel, scale=DEPLOY_CFG["dof_vel_scale"],
                                     noise=Unoise(n_min=-0.5, n_max=0.5), params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)})
        actions = ObservationTermCfg(func=mdp.last_action)
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            for name in ("ang_vel", "gravity_vec", "commands", "dof_pos", "dof_vel", "actions"):
                getattr(self, name).clip = (-DEPLOY_CFG["clip_obs"], DEPLOY_CFG["clip_obs"])
    @configclass
    class CriticCfg(PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class HistoryObservationsCfg(ObservationsCfg):
    @configclass
    class HistoryPolicyCfg(ObservationsCfg.PolicyCfg):
        history_length = HISTORY_FRAMES
        flatten_history_dim = False

    @configclass
    class VelocityCriticCfg(ObservationsCfg.CriticCfg):
        base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)

    policy: HistoryPolicyCfg = HistoryPolicyCfg()
    critic: VelocityCriticCfg = VelocityCriticCfg()
