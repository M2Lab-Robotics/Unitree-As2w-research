from pathlib import Path
from deploy.common.runtime import load_config
CONFIG = load_config()
import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg, DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


AS2W_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        root_link_name="base_link",
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=str(Path(__file__).resolve().parents[3] / "as2w_model/as2w_sim.urdf"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=1.0e-9,
            rest_offset=-0.004,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.5),
        joint_pos=dict(zip(CONFIG["joint_names"], CONFIG["default_dof_pos"])),
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=["^(?!.*_foot).*"],
            effort_limit={".*_hip": 60.0, ".*_thigh": 60.0, ".*_calf": 90.0},
            velocity_limit={".*_hip": 25.0, ".*_thigh": 25.0, ".*_calf": 16.67},
            stiffness=dict(zip(CONFIG["joint_names"][:12], CONFIG["rl_kp"][:12])),
            damping=dict(zip(CONFIG["joint_names"][:12], CONFIG["rl_kd"][:12])),
            friction=0.0,
            min_delay=0,
            max_delay=3,
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot"],
            effort_limit=15.0,
            velocity_limit=98.47,
            stiffness=0.0,
            damping=dict(zip(CONFIG["joint_names"][12:], CONFIG["rl_kd"][12:])),
            friction=0.0,
            min_delay=0,
            max_delay=3,
        ),
    },
)



AS2W_PLAY_CFG = AS2W_CFG.copy()
