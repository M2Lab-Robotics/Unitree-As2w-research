"""Run a passive AS2W gravity/contact test; no policy, actuators or robot IO."""

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np


def load_scene():
    path = Path(__file__).resolve().parents[1] / "as2w_model/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("drop").id)
    mujoco.mj_forward(model, data)
    return model, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without a window")
    parser.add_argument("--seconds", type=float, default=5.0, help="Simulated duration (default: 5)")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    model, data = load_scene()
    if model.nq != 23 or model.nv != 22 or model.nu != 0:
        raise RuntimeError("Expected a floating base, 16 passive joints and no actuators")
    floor = model.geom("floor").id
    base = model.body("base_link").id
    initial_z = float(data.xpos[base, 2])
    initial_contacts = []
    for contact in data.contact:
        initial_contacts.append({
            "body1": model.body(model.geom_bodyid[contact.geom1]).name,
            "body2": model.body(model.geom_bodyid[contact.geom2]).name,
            "distance_m": float(contact.dist),
        })
    print("Passive drop test: no motor control; falling and collapsing are expected.", flush=True)
    print("Initial contacts: " + json.dumps(initial_contacts), flush=True)
    peak_contacts = 0
    floor_contact_steps = 0
    lowest_base_z = initial_z
    steps = 0

    def advance():
        nonlocal peak_contacts, floor_contact_steps, lowest_base_z, steps
        previous_time = data.time
        mujoco.mj_step(model, data)
        if data.time <= previous_time or not (
            np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            and np.isfinite(data.qacc).all()
        ):
            raise RuntimeError("Physics produced non-finite state or reset simulation time")
        warnings = [mujoco.mjtWarning(i).name for i, item in enumerate(data.warning) if item.number]
        if warnings:
            raise RuntimeError(f"MuJoCo warnings: {warnings}")
        # mj_step advances qpos; refresh derived body positions and contacts.
        mujoco.mj_forward(model, data)
        peak_contacts = max(peak_contacts, data.ncon)
        floor_contact_steps += int(any(
            c.geom1 == floor or c.geom2 == floor for c in data.contact
        ))
        lowest_base_z = min(lowest_base_z, float(data.xpos[base, 2]))
        steps += 1

    target_steps = math.ceil(args.seconds / model.opt.timestep)
    if args.headless:
        for _ in range(target_steps):
            advance()
    else:
        from mujoco import viewer

        with viewer.launch_passive(model, data) as window:
            with window.lock():
                window.cam.lookat[:] = [0, 0, 0.25]
                window.cam.distance = 1.8
                window.cam.azimuth = 135
                window.cam.elevation = -20
                window.opt.geomgroup[0] = 0
            deadline = time.monotonic()
            while window.is_running() and steps < target_steps:
                advance()
                window.sync()
                deadline += model.opt.timestep
                time.sleep(max(0.0, deadline - time.monotonic()))
    print(json.dumps({
        "steps": steps,
        "simulated_seconds": float(data.time),
        "initial_base_z_m": initial_z,
        "final_base_z_m": float(data.xpos[base, 2]),
        "lowest_base_z_m": lowest_base_z,
        "peak_contacts": peak_contacts,
        "floor_contact_steps": floor_contact_steps,
        "actuators": model.nu,
        "finite_state": True,
        "note": "Numerical/contact smoke test only; initial self-intersections remain to be resolved.",
    }, indent=2))


if __name__ == "__main__":
    main()
