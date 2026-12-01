"""Preview the manufacturer's AS2W URDF without editing it or stepping physics."""

import argparse
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def load_model():
    model_dir = Path(__file__).resolve().parents[1] / "as2w_model"
    robot = ET.parse(model_dir / "as2w.urdf").getroot()
    extension = robot.find("mujoco")
    if extension is None:
        extension = ET.SubElement(robot, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    # URDF import strips directories by default. Resolve the existing meshes
    # explicitly and retain visual geometry and named fixed bodies for inspection.
    compiler.set("meshdir", str(model_dir / "meshes"))
    compiler.set("discardvisual", "false")
    compiler.set("fusestatic", "false")
    model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    data = mujoco.MjData(model)
    # Display pose only: within the URDF limits, not a validated standing target.
    for leg in ("FL", "FR", "RL", "RR"):
        for part, angle in (("hip", 0.0), ("thigh", 0.7), ("calf", -1.4), ("foot", 0.0)):
            joint = model.joint(f"{leg}_{part}")
            data.qpos[joint.qposadr[0]] = angle
    mujoco.mj_forward(model, data)
    return model, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Load the model without a window")
    args = parser.parse_args()
    model, data = load_model()
    if model.njnt != 16 or not np.isfinite(data.xpos).all():
        raise RuntimeError("Unexpected joint count or non-finite body positions")
    print(f"MuJoCo {mujoco.__version__}: {model.njnt} joints, {model.nmesh} meshes, "
          f"{model.nu} actuators (none configured).", flush=True)
    print("Static preview: fixed base, display pose only; no physics stepping or robot IO.", flush=True)
    if args.headless:
        return
    from mujoco import viewer

    with viewer.launch_passive(model, data) as window:
        with window.lock():
            window.cam.lookat[:] = data.xpos[model.body("base_link").id]
            window.cam.lookat[2] -= 0.12
            window.cam.distance = 1.5
            window.cam.azimuth = 135
            window.cam.elevation = -20
            window.opt.geomgroup[0] = 0  # Hide collision meshes; show visual meshes.
        while window.is_running():
            window.sync()
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
