from __future__ import annotations
from deploy.common.runtime import load_config
DEPLOY_CFG = load_config()
import math
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import (
    SceneEntityCfg,
    EventTermCfg,
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    CurriculumTermCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import as2w_tasks.mdp as mdp
import isaaclab.envs.mdp.rewards as isaaclab_rewards
import as2w_tasks.mdp.rewards as custom_rewards
from as2w_tasks.assets.as2w import AS2W_CFG as Robot_CFG
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
import as2w_tasks.terrains as custom_terrain_gen



BASE_LINK_NAME = "base_link"
FOOT_LINK_NAME = ".*_foot"
LEG_JOINT_NAMES = [
    "FR_hip", "FR_thigh", "FR_calf",
    "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
]
WHEEL_JOINT_NAMES = [
    "FR_foot", "FL_foot", "RR_foot", "RL_foot",
]
JOINT_NAMES = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES
HIP_JOINT_NAMES = ["FR_hip", "FL_hip", "RR_hip", "RL_hip"]
THIGH_JOINT_NAMES = ["FR_thigh", "FL_thigh", "RR_thigh", "RL_thigh"]
CALF_JOINT_NAMES = ["FR_calf", "FL_calf", "RR_calf", "RL_calf"]


# =============================================================================
# region -- Scene --
# =============================================================================
@configclass
class SceneCfg(InteractiveSceneCfg):
    replicate_physics = False
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=10,
            num_cols=20,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
                "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                    proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.20), platform_width=2.0
                ),
                "perlin_rough": custom_terrain_gen.HfPerlinNoiseTerrainCfg(
                    proportion=0.2, noise_range=(0.00, 0.10), noise_step=0.005,
                    frequency=0.7, octaves=2, lacunarity=2.0, persistence=0.5, border_width=0.25,
                ),
                "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.2, noise_range=(0.00, 0.05), noise_step=0.005, border_width=0.25,
                ),
                "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                    proportion=0.2, step_height_range=(0.05, 0.23), step_width=0.3,
                    platform_width=3.0, border_width=1.0, holes=False,
                ),
                "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                    proportion=0.2, step_height_range=(0.05, 0.23), step_width=0.3,
                    platform_width=3.0, border_width=1.0, holes=False,
                ),
            },
            seed=1,
        ),
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = Robot_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot_contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(?!sensor.*).*",
        history_length=3,
        track_air_time=True,
    )
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    height_scanner_base = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=(0.1, 0.1)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=1000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.6, 0.6, 0.6), intensity=1000.0),
    )
# endregion -- Scene --

# =============================================================================
# region -- Commands --
# =============================================================================

@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandMultiSamplingCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        initial_zero_command_steps=50,
        rel_heading_envs=0.0,
        heading_command=False,
        ranges=mdp.UniformVelocityCommandMultiSamplingCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-math.pi / 4, math.pi / 4),
        ),
    )

# endregion -- Commands --

# =============================================================================
# region -- Observations --
# =============================================================================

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

# endregion -- Observations --

# =============================================================================
# region -- Actions --
# =============================================================================

@configclass
class ActionsCfg:
    leg_joint_pos = mdp.JointPositionLowPassActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale={".*_hip": 0.125, ".*_thigh": 0.25, ".*_calf": 0.25},
        use_default_offset=True,
        clip={".*": (-1.0, 1.0)},
        preserve_order=True,
        control_frequency=50.0,
        cut_off_frequency=5.0,
        order=1,
    )
    wheel_joint_vel = mdp.JointVelocityLowPassActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        preserve_order=True,
        scale=5.0,
        use_default_offset=True,
        clip={".*": (-1.0, 1.0)},
        control_frequency=50.0,
        cut_off_frequency=15.0,
        order=1,
    )

# endregion -- Actions --


# =============================================================================
# region -- Rewards --
# =============================================================================

@configclass
class RewardsCfg:
    # 速度追踪（收紧 std=0.40 提升对微偏航与前后漂移的敏感度，适度提高 y/yaw 权重）
    track_lin_vel_x_exp = RewardTermCfg(
        func=custom_rewards.custom_track_lin_vel_x_exp,
        weight=0.85,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )
    track_lin_vel_y_exp = RewardTermCfg(
        func=custom_rewards.custom_track_lin_vel_y_exp,
        weight=1.10,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=custom_rewards.custom_track_ang_vel_z_exp,
        weight=0.95,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )
    # 姿态与角速度（isaaclab 自带）
    lin_vel_z_l2 = RewardTermCfg(func=isaaclab_rewards.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewardTermCfg(func=isaaclab_rewards.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewardTermCfg(func=isaaclab_rewards.flat_orientation_l2, weight=-0.5)
    # 关节力矩/加速度（isaaclab 自带 joint_acc_l2）
    joint_torques_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_torques_l2,
        weight=-2.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES)},
    )
    leg_joint_acc_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    wheel_joint_acc_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_acc_l2,
        weight=-2.5e-9,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )
    wheel_joint_vel_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_vel_l2,
        weight=-2.5e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )
    # 高度与接触（isaaclab 自带 base_height_l2, undesired_contacts）
    base_height_l2 = RewardTermCfg(
        func=custom_rewards.custom_base_height_l2,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "sensor_cfg": SceneEntityCfg("height_scanner_base"),
            "target_height": 0.40,
            "terrain_height_threshold": (-0.5, 0.5),
        },
    )
    undesired_contacts = RewardTermCfg(
        func=isaaclab_rewards.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[f"^(?!.*{FOOT_LINK_NAME}).*"]),
            "threshold": 0.1,
        },
    )
    action_rate_l2 = RewardTermCfg(
            func=custom_rewards.custom_action_rate_l2_with_clip,
            weight=-0.01,
            params={
                "threshold": 7.0,
            }
        )
    # as2w_tasks/mdp/rewards.py
    stand_still_without_cmd = RewardTermCfg(
        func=custom_rewards.stand_still_without_cmd,
        weight=-0.25,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
        },
    )
    hip_deviation_l2 = RewardTermCfg(
        func=custom_rewards.hip_deviation_l2,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_JOINT_NAMES)},
    )
    joint_deviation_l2 = RewardTermCfg(
        func=custom_rewards.joint_deviation_l2,
        weight=-0.45,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    leg_action_l2 = RewardTermCfg(
        func=custom_rewards.leg_action_l2,
        weight=-0.01,
        params={"action_term_name": "leg_joint_pos"},
    )
    leg_fore_aft_l2 = RewardTermCfg(
        func=custom_rewards.leg_fore_aft_l2,
        weight=-0.6,
        params={
            "thigh_asset_cfg": SceneEntityCfg("robot", joint_names=THIGH_JOINT_NAMES, preserve_order=True),
            "calf_asset_cfg": SceneEntityCfg("robot", joint_names=CALF_JOINT_NAMES, preserve_order=True),
        },
    )


# =============================================================================
# region -- Events --
# =============================================================================

@configclass
class EventCfg:
    randomize_base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "mass_distribution_params": (-1.5, 2.5),
            "operation": "add",
        },
    )
    randomize_foot_physics_material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot"),
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.35, 1.1),
            "restitution_range": (0.0, 0.1),
            "make_consistent": True,
            "num_buckets": 4000,
        },
    )
    randomize_rigid_body_inertia = EventTermCfg(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "inertia_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    randomize_com_positions = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "com_range": {
                "x": (-0.03, 0.03),
                "y": (-0.03, 0.03),
                "z": (-0.03, 0.03),
            },
        },
    )
    randomize_joint_parameters = EventTermCfg(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 0.08),
            "armature_distribution_params": (0.002, 0.015),
            "operation": "abs",
        },
    )
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (0.0, 0.15),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.15, 0.15),
                "z": (-0.2, 0.2),
                "roll": (-0.35, 0.35),
                "pitch": (-0.35, 0.35),
                "yaw": (-0.35, 0.35),
            },
        },
    )
    randomize_reset_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.85, 1.15),
            "velocity_range": (0.0, 0.0),
        },
    )
    randomize_apply_external_force_torque = EventTermCfg(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "force_range": (-10.0, 10.0),
            "torque_range": (-10.0, 10.0),
        },
    )
    randomize_actuator_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity_subset,
        mode="interval",
        interval_range_s=(5.0, 9.0),
        params={
            "no_push_ratio": 0.25,
            "velocity_range": {
                "x": (-0.9, 0.9),
                "y": (-0.7, 0.7),
                "z": (0.0, 0.0),
                "roll": (-0.7, 0.7),
                "pitch": (-0.7, 0.7),
                "yaw": (0.0, 0.0),
            },
        },
    )
    sustained_push_robot = EventTermCfg(
        func=mdp.apply_sustained_external_force_torque,
        mode="interval",
        is_global_time=True,
        interval_range_s=(0.02, 0.02),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "no_push_ratio": 0.25,
            "duration_range": (0.1, 2.0),
            "cooldown_range": (2.5, 5.5),
            "force_range": ((-80.0, 80.0), (-70.0, 70.0), (-30.0, 30.0)),
            "torque_range": ((-6.0, 6.0), (-6.0, 6.0), (0.0, 0.0)),
        },
    )

# endregion -- Events --


# =============================================================================
# region -- Terminations --
# =============================================================================

@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    # base_orientation = TerminationTermCfg(
    #     func=mdp.bad_orientation,
    #     params={"asset_cfg": SceneEntityCfg("robot"), "limit_angle": math.pi / 2},
    # )
    # base_height_below_minimum = TerminationTermCfg(
    #     func=mdp.root_height_below_minimum,
    #     params={"asset_cfg": SceneEntityCfg("robot"), "minimum_height": 0.15},
    # )
    base_contact = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("robot_contact_sensor", body_names=[BASE_LINK_NAME]), "threshold": 1.0},
    )
    hip_contact = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("robot_contact_sensor", body_names=".*hip"), "threshold": 1.0},
    )
    terrain_out_of_bounds = TerminationTermCfg(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )


# =============================================================================
# Curriculum
# =============================================================================

@configclass
class CurriculumCfg:
    velocity_commands = None


# =============================================================================
# LocomotionEnvCfg
# =============================================================================

def _smaller_scene_for_playing(env_cfg: "LocomotionEnvCfg") -> None:
    env_cfg.scene.num_envs = 50
    env_cfg.scene.env_spacing = 2.5
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 5 * 2**15


@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):

    base_link_name = BASE_LINK_NAME
    foot_link_name = FOOT_LINK_NAME
    leg_joint_names = LEG_JOINT_NAMES
    wheel_joint_names = WHEEL_JOINT_NAMES
    joint_names = JOINT_NAMES

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    viewer = ViewerCfg(
        eye=(5.0, 5.0, 4.0),
        resolution=(1920, 1080),
        lookat=(-2.0, -2.0, 0.0),
        origin_type="world",
        env_index=0,
        asset_name="robot",
    )
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.visual_material = None
        self.terminations.terrain_out_of_bounds = None
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.disable_contact_processing = False
        # Keep constant wrench disabled (unobservable for stateless 57-dim MLP); use mass/COM + push_robot instead.
        self.events.randomize_apply_external_force_torque = None
        if self.joint_names != DEPLOY_CFG["joint_names"]:
            raise ValueError("Training and deployment joint order disagree")
        self.actions.leg_joint_pos.scale = dict(zip(self.leg_joint_names, DEPLOY_CFG["action_scale"][:12]))
        self.actions.wheel_joint_vel.scale = dict(zip(self.wheel_joint_names, DEPLOY_CFG["action_scale"][12:]))
        self.actions.leg_joint_pos.cut_off_frequency = DEPLOY_CFG["filter_cutoff_hz"][0]
        self.actions.wheel_joint_vel.cut_off_frequency = DEPLOY_CFG["filter_cutoff_hz"][12]
        # Isaac Lab clips processed joint targets, not normalized actions.
        self.actions.leg_joint_pos.clip = {
            name: (DEPLOY_CFG["default_dof_pos"][i] + DEPLOY_CFG["action_scale"][i]*DEPLOY_CFG["clip_actions_lower"][i],
                   DEPLOY_CFG["default_dof_pos"][i] + DEPLOY_CFG["action_scale"][i]*DEPLOY_CFG["clip_actions_upper"][i])
            for i, name in enumerate(self.leg_joint_names)}
        self.actions.wheel_joint_vel.clip = {
            name: (DEPLOY_CFG["action_scale"][i]*DEPLOY_CFG["clip_actions_lower"][i],
                   DEPLOY_CFG["action_scale"][i]*DEPLOY_CFG["clip_actions_upper"][i])
            for i, name in enumerate(self.wheel_joint_names, start=12)}


        # sim.physics_material 需引用 scene.terrain, 在运行时设置
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "multiply"
        self.sim.physics_material.restitution_combine_mode = "multiply"

        # 传感器 update_period 依赖 self.sim.dt, 在运行时设置
        if getattr(self.scene, "robot_contact_sensor", None) is not None:
            self.scene.robot_contact_sensor.update_period = self.sim.dt
        if getattr(self.scene, "contact_forces", None) is not None:
            self.scene.contact_forces.update_period = self.sim.dt


        # ---------- Curriculum ----------
        self.curriculum.command_x_levels = CurriculumTermCfg(
            func=mdp.command_axis_levels_vel,
            params={
                "reward_term_name": "track_lin_vel_x_exp",
                "range_multiplier": (0.1, 1.0),
                "upper_threshold": 0.8,
                "lower_threshold": 0.5,
                "ema_alpha": 0.5,
            },
        )
        self.curriculum.command_y_levels = CurriculumTermCfg(
            func=mdp.command_axis_levels_vel,
            params={
                "reward_term_name": "track_lin_vel_y_exp",
                "range_multiplier": (0.1, 1.0),
                "upper_threshold": 0.8,
                "lower_threshold": 0.5,
                "ema_alpha": 0.5,
            },
        )
        self.curriculum.command_z_levels = CurriculumTermCfg(
            func=mdp.command_axis_levels_vel,
            params={
                "reward_term_name": "track_ang_vel_z_exp",
                "range_multiplier": (0.1, 1.0),
                "upper_threshold": 0.8,
                "lower_threshold": 0.5,
                "ema_alpha": 0.5,
            },
        )
        if self.scene.terrain.terrain_type == "generator":
            self.curriculum.terrain_levels = CurriculumTermCfg(func=mdp.terrain_levels_vel)

        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if getattr(self.scene.terrain, "terrain_generator", None) is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if getattr(self.scene.terrain, "terrain_generator", None) is not None:
                self.scene.terrain.terrain_generator.curriculum = False

        self._disable_zero_weight_rewards()

    def _disable_zero_weight_rewards(self):
        for attr in dir(self.rewards):
            if not attr.startswith("__"):
                reward_attr = getattr(self.rewards, attr)
                if not callable(reward_attr) and getattr(reward_attr, "weight", None) == 0:
                    setattr(self.rewards, attr, None)


@configclass
class LocomotionPlayEnvCfg(LocomotionEnvCfg):

    def __post_init__(self) -> None:
        self.scene.num_envs = 20
        super().__post_init__()
        self.scene.robot = Robot_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _smaller_scene_for_playing(self)

        self.commands.base_velocity.bang_bang_envs = 0.5

        if getattr(self, "curriculum", None) is not None:
            if getattr(self.curriculum, "command_x_levels", None) is not None:
                self.curriculum.command_x_levels.params["range_multiplier"] = (1.0, 1.0)
            if getattr(self.curriculum, "command_y_levels", None) is not None:
                self.curriculum.command_y_levels.params["range_multiplier"] = (1.0, 1.0)
            if getattr(self.curriculum, "command_z_levels", None) is not None:
                self.curriculum.command_z_levels.params["range_multiplier"] = (1.0, 1.0)
