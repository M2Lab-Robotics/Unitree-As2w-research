"""Asset portability and engine mapping guard tests; Isaac itself needs a GPU."""
import importlib.util
from pathlib import Path
import shutil
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from deploy.common.config import ROOT, load_config


def module(path):
    spec = importlib.util.spec_from_file_location("audit_module", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_asset_paths_survive_relocation_and_detect_axis_error(tmp_path, monkeypatch):
    clone = tmp_path / "team checkout"
    shutil.copytree(ROOT / "as2w_model", clone / "as2w_model")
    shutil.copytree(ROOT / "deploy/configs", clone / "deploy/configs")
    checker = module(ROOT / "training/scripts/preflight.py")
    checker.ROOT = clone
    monkeypatch.chdir(tmp_path)
    checker.check_assets()
    path = clone / "as2w_model/as2w.xml"
    tree = ET.parse(path)
    tree.find(".//joint[@name='FR_hip']").set("axis", "-1 0 0")
    tree.write(path)
    with pytest.raises(AssertionError):
        checker.check_assets()


class Tensor:
    def __init__(self, values): self.values = np.asarray(values)
    def __getitem__(self, key): return Tensor(self.values[key])
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.values


@pytest.mark.parametrize("reorder", [False, True])
def test_engine_guard_resolves_native_order_and_rejects_observation_swap(reorder):
    check = module(ROOT / "training/as2w_tasks/validation.py").validate_environment
    cfg = load_config()
    native = list(reversed(cfg["joint_names"])) if reorder else cfg["joint_names"][:]
    ids = [native.index(n) for n in cfg["joint_names"]] if reorder else slice(None)
    entity = NS(joint_ids=ids)
    terms = [NS(params={}) for _ in cfg["observations"]]
    terms[3].params = {"asset_cfg": entity, "wheel_asset_cfg": NS(joint_ids=[native.index(n) for n in cfg["joint_names"][12:]])}
    terms[4].params = {"asset_cfg": NS(joint_ids=ids)}
    observation_manager = NS(group_obs_dim={"policy": (57,)}, active_terms={"policy": cfg["observations"]},
                             _group_obs_term_cfgs={"policy": terms})
    actions = {"leg_joint_pos": NS(_joint_names=cfg["joint_names"][:12]),
               "wheel_joint_vel": NS(_joint_names=cfg["joint_names"][12:])}
    robot = NS(joint_names=native, data=NS(default_joint_pos=Tensor([[cfg["default_dof_pos"][cfg["joint_names"].index(n)] for n in native]])))
    env = NS(observation_manager=observation_manager, scene={"robot": robot}, step_dt=.02,
             action_manager=NS(active_terms=list(actions), get_term=actions.get))
    env.unwrapped = env
    check(env, cfg)
    entity.joint_ids = [native.index(n) for n in cfg["joint_names"]]
    entity.joint_ids[0], entity.joint_ids[1] = entity.joint_ids[1], entity.joint_ids[0]
    with pytest.raises(ValueError, match="observation joint order"):
        check(env, cfg)


def test_simplified_collisions_have_zero_self_penetration_in_working_poses():
    mujoco = pytest.importorskip("mujoco")
    cfg = load_config()
    model = mujoco.MjModel.from_xml_path(str((ROOT / "as2w_model/plane_terrain.xml").resolve()))
    data = mujoco.MjData(model)
    for hip in (-0.25, 0.0, 0.25):
        for thigh in (-0.5, 0.0, 0.7, 1.5):
            for calf in (-2.4, -1.4, -0.9):
                mujoco.mj_resetData(model, data)
                data.qpos[2] = 0.8
                for leg in ("FR", "FL", "RR", "RL"):
                    for suf, val in (("hip", hip), ("thigh", thigh), ("calf", calf), ("foot", 0.0)):
                        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{suf}")
                        data.qpos[model.jnt_qposadr[jid]] = val
                mujoco.mj_forward(model, data)
                penetrations = [data.contact[i].dist for i in range(data.ncon) if data.contact[i].dist < 0]
                assert not penetrations, f"Self-collision at hip={hip}, thigh={thigh}, calf={calf}: {penetrations}"


def test_front_shoulders_clear_head_across_full_hip_limits():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str((ROOT / "as2w_model/as2w.xml").resolve()))
    data = mujoco.MjData(model)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    jt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "JT128")
    # Head/neck/crown/chin/handle geoms (all base_link collision geoms except main torso[0]) + JT128
    base_cols = [g for g in range(model.ngeom) if model.geom_bodyid[g] == base_id and model.geom_contype[g] != 0]
    head_geoms = set(base_cols[1:] + [g for g in range(model.ngeom) if model.geom_bodyid[g] == jt_id and model.geom_contype[g] != 0])
    fl_hip_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "FL_hip")]
    fr_hip_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "FR_hip")]
    for h in np.linspace(-0.785, 0.785, 17):
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 2.0
        data.qpos[fl_hip_adr] = h
        data.qpos[fr_hip_adr] = -h
        mujoco.mj_forward(model, data)
        head_hits = [
            data.contact[i].dist for i in range(data.ncon)
            if data.contact[i].dist < -1e-4 and (data.contact[i].geom1 in head_geoms or data.contact[i].geom2 in head_geoms)
        ]
        assert not head_hits, f"False shoulder-to-head collision at hip={h:+.3f} rad: {head_hits}"


def test_action_clip_supports_full_wheel_speed_without_saturation():
    cfg = load_config()
    wheel_radius = 0.086
    for idx in cfg["wheel_indices"]:
        max_wheel_vel = cfg["action_scale"][idx] * cfg["clip_actions_upper"][idx]
        min_wheel_vel = cfg["action_scale"][idx] * cfg["clip_actions_lower"][idx]
        assert max_wheel_vel * wheel_radius >= 1.2, f"Wheel {idx} max speed too low: {max_wheel_vel * wheel_radius}"
        assert min_wheel_vel * wheel_radius <= -1.2, f"Wheel {idx} min speed too high: {min_wheel_vel * wheel_radius}"
    for idx in range(12):
        assert cfg["clip_actions_upper"][idx] >= 3.0 and cfg["clip_actions_lower"][idx] <= -3.0
