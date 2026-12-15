"""AS2W names and the policy configuration shared with deployment."""

from deploy.common.config import load_config


DEPLOY_CFG = load_config()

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
