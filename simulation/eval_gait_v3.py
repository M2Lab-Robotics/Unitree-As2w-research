"""Paired, deterministic Student evaluation. Run via python -m simulation.eval_gait_v3."""

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from deploy.common.config import ROOT, load_config
from deploy.common.runtime import PolicyRuntime
from simulation.runner import StanceDiagnostics, base_body_velocity, run_simulation

POSES = [(-6, 2, -3), (-3, -3, 2), (1, 1, -1), (4, -2, 3), (7, 3, -2)]
FLAT = {
    "stand": (0, 0, 0),
    "forward": (0.6, 0, 0),
    "lateral": (0, 0.25, 0),
    "turn": (0, 0, 0.5),
    "push": (0, 0, 0),
}


def cases(holdout):
    for mu in (0.4, 0.6, 1.0):
        for name, pose in itertools.product(FLAT, POSES if holdout else [(0, 0, 0)]):
            yield name, mu, pose, 0, FLAT[name]
        for h, speed, pose in itertools.product(
            (12, 16, 20) if holdout else (12, 16),
            (0.4, 0.6),
            POSES if holdout else [(-8, 0, 0), (0, 0, 0), (8, 0, 0)],
        ):
            yield "stairs", mu, pose, h, (speed, 0, 0)


def wheel_forces(model, data, wheels):
    """World force on each wheel, summed before taking absolute values."""
    forces = np.zeros((4, 3))
    wrench = np.empty(6)
    for i, c in enumerate(data.contact):
        if c.efc_address < 0:
            continue
        g1, g2 = c.geom
        if g2 in wheels and model.geom_bodyid[g1] == 0:
            wheel, sign = g2, 1
        elif g1 in wheels and model.geom_bodyid[g2] == 0:
            wheel, sign = g1, -1
        else:
            continue
        mj.mj_contactForce(model, data, i, wrench)
        forces[wheels.index(wheel)] += sign * (wrench[:3] @ c.frame.reshape(3, 3))
    return forces


class Trial:
    def __init__(self, height):
        self.h = height / 100
        self.width = 0.25 if height == 20 else 0.28
        self.trace = None
        self.passed = self.hold = 0
        self.hit = self.two = None
        self.fell = self.out = False
        self.rows = []

    def __call__(self, model, d, base, targets):
        if self.trace is None:
            self.trace = StanceDiagnostics(model, d, base)
        else:
            self.trace.sample(d)
        wheels = self.trace.wheels
        f = wheel_forces(model, d, wheels)
        pos = d.geom_xpos[wheels]
        self.fell |= bool(d.xmat[base, 8] < math.cos(0.8))
        shear = []
        if self.h:
            self.out |= abs(float(d.xpos[base, 1])) > 0.5
            if self.hit is None:
                for c in d.contact:
                    if c.efc_address < 0:
                        continue
                    a, b = c.geom
                    if a in wheels:
                        a, b = b, a
                    if (
                        b in wheels[:2]
                        and model.geom_bodyid[a] == 0
                        and model.geom_type[a] == mj.mjtGeom.mjGEOM_BOX
                        and abs(model.geom_pos[a, 0] - 1.125 - self.width / 2) < 1e-5
                    ):
                        self.hit = len(self.rows)
                        break
            level = np.maximum(0, np.floor((pos[:, 0] - 1.125) / self.width) + 1)
            supported = (f[:, 2] > 2) & (abs(pos[:, 2] - 0.086 - level * self.h) < min(0.45 * self.h, 0.025))
            crossed = pos[:, 0].min() >= 1.145 + self.passed * self.width
            good = crossed and supported.sum() >= 3 and not (self.out or self.fell)
            self.hold = self.hold + 1 if good else 0
            if self.hold == 5:
                self.passed += 1
                self.hold = 0
                if self.passed == 2:
                    self.two = d.time
        else:
            for g, force in zip(wheels, f):
                axis = d.geom_xmat[g].reshape(3, 3)[:2, 2]
                if force[2] > 10:
                    shear.append(abs(axis @ force[:2]) / (np.linalg.norm(axis) * force[2]))
        v = base_body_velocity(model, d, base)
        self.rows.append((targets[12:].copy(), shear, v[[3, 4, 2]]))

    def report(self, name, cmd, mu):
        if self.trace.contact_mu - {mu} or (not self.fell and self.trace.contact_mu != {mu}):
            raise ValueError(f"Unexpected wheel friction {self.trace.contact_mu}")
        a = np.asarray(self.trace.samples)
        result = {
            "fell": self.fell,
            "lateral_exit": self.out,
            "final_xyz": a[-1, 1:4].tolist(),
            "peak_tilt_deg": a[:, 16].max(),
        }
        if self.h:
            w = a[self.hit : self.hit + 50] if self.hit is not None else None
            return dict(
                result,
                passed=self.passed,
                second_s=self.two,
                success=bool(self.two and self.two <= 6.000001 and not self.out and not self.fell),
                hit_s=None if w is None else w[0, 0],
                min_vx=None if w is None else w[:, 12].min(),
                peak_pitch_rate=None if w is None else abs(w[:, 15]).max(),
            )
        start = {"stand": 2, "push": 5}.get(name, 4) * 50 - 1
        b = a[start:]
        t = np.array([row[0] for row in self.rows[start:]])
        shear = [s for row in self.rows[start:] for s in row[1]]
        valid_slip = b[:, 17][np.isfinite(b[:, 17])]
        if not self.fell and (not shear or not valid_slip.size):
            raise ValueError("Missing loaded wheel measurements")
        result.update(
            drift=float(np.linalg.norm(b[-1, 1:3] - b[0, 1:3])),
            speed=float(np.linalg.norm(b[:, 12:14], axis=1).mean()),
            yaw=float(abs(b[:, 14]).mean()),
            span_ptp=np.ptp(b[:, 4:6], axis=0).tolist(),
            slip=float(valid_slip.mean()) if valid_slip.size else None,
            shear_median=float(np.median(shear)) if shear else None,
            shear_p95=float(np.percentile(shear, 95)) if shear else None,
            support_fraction=len(shear) / (4 * len(b)),
            target_mean=t.mean(0).tolist(),
            target_abs=abs(t).mean(0).tolist(),
        )
        if name == "push":
            moving = np.flatnonzero(np.linalg.norm(a[150:, 12:14], axis=1) > 0.05)
            result["recovery_s"] = (int(moving[-1]) + 1) * 0.02 if moving.size else 0.0
        if any(cmd):
            axis = int(np.argmax(cmd))
            speeds = np.array([row[2][axis] for row in self.rows[49:100]])
            result.update(
                axis_speed=speeds.mean(),
                error=abs(speeds - cmd[axis]).mean() / cmd[axis],
                brake_m=np.linalg.norm(np.diff(a[99:200, 1:3], axis=0), axis=1).sum(),
            )
        return result


def evaluate(policy, holdout, diagnostics=False):
    cfg = load_config(policy.with_suffix(".yaml"))
    rt = PolicyRuntime(policy, cfg)
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    for name, mu, pose, h, cmd in cases(holdout):
        rt.reset()
        trial = Trial(h)
        observer = trial
        if diagnostics:
            from simulation.gait_v31_diagnostics import Diagnostics
            diag = Diagnostics(rt)

            def observer(model, data, base, targets):
                trial(model, data, base, targets)
                diag.sample(model, data, base)
        x, y, yaw = pose
        scene = ROOT / "as2w_model" / (f"stairs_{h}cm.xml" if h else "plane_terrain.xml")
        with contextlib.redirect_stdout(io.StringIO()):
            run_simulation(
                dict(cfg, initial_base_position=[x / 100, y / 100, 0.60]),
                rt,
                scene=scene,
                policy=policy,
                command=cmd,
                headless=True,
                keyboard=False,
                seconds=10,
                friction=mu,
                stop_at=2 if not h and any(cmd) else None,
                push_at=3 if name == "push" else None,
                initial_yaw=math.radians(yaw),
                observer=observer,
            )
        yield dict(
            case=[name, mu, pose, h, cmd],
            model=digest,
            xml=hashlib.sha256(scene.read_bytes()).hexdigest(),
            mujoco=mj.__version__,
            **trial.report(name, cmd, mu),
            **(diag.report(trial, name) if diagnostics else {}),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    for row in evaluate(args.policy, args.holdout, args.diagnostics):
        print(json.dumps(row, allow_nan=False), flush=True)
