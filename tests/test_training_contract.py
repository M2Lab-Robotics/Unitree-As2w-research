"""Asset portability and engine mapping guard tests; Isaac itself needs a GPU."""
import importlib.util
from pathlib import Path
import shutil
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from deploy.common.runtime import ROOT, load_config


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
