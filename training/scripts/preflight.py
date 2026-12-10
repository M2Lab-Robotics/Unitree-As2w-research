"""Validate portable asset paths and named joint mappings without launching Isaac."""
import argparse
import importlib.metadata as metadata
from pathlib import Path
import platform
import sys
import subprocess
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.common.runtime import load_config


def check_assets():
    cfg = load_config()
    urdf_path = ROOT / "as2w_model/as2w_real.urdf"
    urdf = ET.parse(urdf_path).getroot()
    movable = {j.attrib["name"]: j for j in urdf.findall("joint") if j.attrib["type"] != "fixed"}
    names = cfg["joint_names"]
    assert len(names) == len(set(names)) == 16, "关节配置必须是16个不重复名称"
    assert set(movable) == set(names), "URDF活动关节与策略配置不一致"
    for i, name in enumerate(names):
        joint = movable[name]
        assert joint.attrib["type"] == ("revolute" if i < 12 else "continuous"), name
        if i < 12:
            limit = joint.find("limit")
            assert float(limit.attrib["lower"]) <= cfg["default_dof_pos"][i] <= float(limit.attrib["upper"]), name
    for mesh in urdf.findall(".//mesh"):
        path = mesh.attrib["filename"]
        assert not Path(path).is_absolute() and "://" not in path, f"不可移植的 mesh 路径：{path}"
        assert (urdf_path.parent / path).is_file(), f"缺失 mesh：{path}"
    sim_urdf_path = ROOT / "as2w_model/as2w_sim.urdf"
    assert sim_urdf_path.is_file(), "缺失简化碰撞仿真模型：as2w_model/as2w_sim.urdf"
    sim_urdf = ET.parse(sim_urdf_path).getroot()
    sim_movable = {j.attrib["name"]: j for j in sim_urdf.findall("joint") if j.attrib["type"] != "fixed"}
    assert set(sim_movable) == set(names), "as2w_sim.urdf 活动关节与策略配置不一致"
    for name in names:
        src_j, sim_j = movable[name], sim_movable[name]
        assert sim_j.attrib["type"] == src_j.attrib["type"], name
        assert sim_j.find("parent").attrib["link"] == src_j.find("parent").attrib["link"], name
        assert sim_j.find("child").attrib["link"] == src_j.find("child").attrib["link"], name
        np.testing.assert_allclose(np.fromstring(sim_j.find("axis").attrib["xyz"], sep=" "),
                                   np.fromstring(src_j.find("axis").attrib["xyz"], sep=" "), err_msg=name)
        np.testing.assert_allclose(np.fromstring(sim_j.find("origin").attrib["xyz"], sep=" "),
                                   np.fromstring(src_j.find("origin").attrib["xyz"], sep=" "), err_msg=name)
        if src_j.attrib["type"] == "revolute":
            src_lim, sim_lim = src_j.find("limit"), sim_j.find("limit")
            np.testing.assert_allclose([float(sim_lim.attrib["lower"]), float(sim_lim.attrib["upper"])],
                                       [float(src_lim.attrib["lower"]), float(src_lim.attrib["upper"])], err_msg=name)
    assert not sim_urdf.findall(".//collision//mesh"), "as2w_sim.urdf 碰撞体应使用简化几何体而非 STL 网格"
    for mesh in sim_urdf.findall(".//visual//mesh"):
        path = mesh.attrib["filename"]
        assert not Path(path).is_absolute() and "://" not in path, f"不可移植的 mesh 路径：{path}"
        assert (sim_urdf_path.parent / path).is_file(), f"缺失 mesh：{path}"
    for scene in ("plane_terrain.xml", "scene_terrain.xml"):
        path = ROOT / "as2w_model" / scene
        for element in ET.parse(path).getroot().iter():
            if element.tag in ("include", "hfield", "texture") and "file" in element.attrib:
                assert (path.parent / element.attrib["file"]).is_file(), element.attrib["file"]
    mjcf = ET.parse(ROOT / "as2w_model/as2w.xml").getroot()
    mj_names = [j.attrib["name"] for j in mjcf.findall(".//joint") if "name" in j.attrib]
    assert set(mj_names) == set(names), "MJCF关节与URDF/策略不一致"
    parent = {child: p for p in mjcf.iter() for child in p}
    for joint in mjcf.findall(".//joint"):
        if "name" not in joint.attrib:
            continue
        name = joint.attrib["name"]
        body = parent[joint]
        source = movable[name]
        assert body.attrib["name"] == source.find("child").attrib["link"], name
        assert parent[body].attrib["name"] == source.find("parent").attrib["link"], name
        def vector(value):
            return np.fromstring(value, sep=" ")
        np.testing.assert_allclose(vector(joint.attrib.get("axis", "0 0 1")),
                                   vector(source.find("axis").attrib["xyz"]), err_msg=name)
        np.testing.assert_allclose(vector(body.attrib.get("pos", "0 0 0")),
                                   vector(source.find("origin").attrib["xyz"]), err_msg=name)
        # This model stores joint frames without rotations or displaced pivots.
        np.testing.assert_allclose(vector(source.find("origin").attrib.get("rpy", "0 0 0")), 0, err_msg=name)
        np.testing.assert_allclose(vector(joint.attrib.get("pos", "0 0 0")), 0, err_msg=name)
        assert not any(k in body.attrib for k in ("quat", "euler", "axisangle", "xyaxes", "zaxis")), name
        if source.attrib["type"] == "revolute":
            limit = source.find("limit")
            np.testing.assert_allclose(vector(joint.attrib["range"]),
                                       [float(limit.attrib["lower"]), float(limit.attrib["upper"])], err_msg=name)
    assert (ROOT / cfg["scene"]).is_file(), "默认MuJoCo场景缺失"
    print("资源检查通过：模型路径、16关节名称/层级/轴向/原点/腿限位一致。")
    for i, name in enumerate(names):
        print(f"  策略[{i:02d}] -> {name} ({'腿位置' if i < 12 else '轮速度'})")
    return cfg


def check_environment():
    assert sys.version_info[:2] == (3, 11), "训练需要独立的Python 3.11环境"
    assert platform.system() == "Linux" and platform.machine() == "x86_64"
    expected = {"numpy": "1.26.0", "torch": "2.7.0", "torchvision": "0.22.0",
                "isaacsim": "5.0.0.0", "rsl-rl-lib": "2.3.3"}
    # Isaac Lab package version is taken from this exact engine checkout below.
    import tomllib
    lab = ROOT / ".deps/IsaacLab"
    commit = subprocess.check_output(["git", "-C", str(lab), "rev-parse", "HEAD"], text=True).strip()
    assert commit == "c91a125c73c8b574878419a9583afc0b63b99f0a", "Isaac Lab提交不符"
    assert (lab / "VERSION").read_text().strip() == "2.2.1", "Isaac Lab引擎版本不符"
    package_cfg = tomllib.loads((lab / "source/isaaclab/config/extension.toml").read_text())
    expected["isaaclab"] = package_cfg["package"]["version"]
    for name, version in expected.items():
        actual = metadata.version(name)
        assert actual.split("+")[0] == version, f"{name}: {actual}，需要{version}"
    for name in ("isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "onnx", "onnxruntime", "scipy", "GitPython", "tensorboard", "PyYAML"):
        metadata.version(name)
    import torch
    assert torch.version.cuda == "12.8", "需要PyTorch cu128版本"
    assert torch.cuda.is_available(), "CUDA不可用，请检查GPU与驱动"
    x = torch.ones(1, device="cuda")
    assert (x + x).item() == 2
    print(f"训练依赖与CUDA检查通过：{torch.cuda.get_device_name(0)}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", action="store_true")
    args = parser.parse_args()
    check_assets()
    if args.environment:
        check_environment()
