"""V4 perceptive evaluation with riser-impact classification and 6-class mutually exclusive outcomes."""

from __future__ import annotations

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
from simulation.eval_gait_v3 import POSES, cases as v3_cases, wheel_forces
from simulation.perceptive_runtime import PerceptivePolicyRuntime
from simulation.runner import StanceDiagnostics, base_body_velocity, run_simulation

SEALED_POSES = [
    (2.5, 3.0, -2.0),
    (0.0, -2.0, 3.0),
    (-2.5, -1.0, -3.0),
    (-5.0, 2.0, 1.0),
    (1.25, -3.0, 2.0),
]
SEALED_FRICTIONS = (0.45, 0.70, 0.95)
STEP1_EDGE_X = 1.125
PRE_EDGE_OFFSET = 0.10


def tread_width_for(height_cm: int, mode: str) -> float:
    """Return physical tread depth (m) for dev or sealed stair scenes."""
    if not height_cm:
        return 0.0
    if mode == "sealed":
        return 0.30 if height_cm == 20 else 0.34
    if mode == "dev":
        return 0.25 if height_cm == 20 else 0.28
    raise ValueError(f"Unknown eval mode: {mode!r}")


def stair_scene_for(height_cm: int, mode: str) -> Path:
    """Return MuJoCo scene XML path for the given height (cm) and eval mode."""
    if not height_cm:
        return ROOT / "as2w_model" / "plane_terrain.xml"
    if mode == "sealed":
        return ROOT / "as2w_model" / f"stairs_{height_cm}cm_sealed.xml"
    if mode == "dev":
        return ROOT / "as2w_model" / f"stairs_{height_cm}cm.xml"
    raise ValueError(f"Unknown eval mode: {mode!r}")


def edge_phase_m(x_m: float, edge_x: float = STEP1_EDGE_X, res: float = 0.10) -> float:
    """Return first-riser phase offset (m) within a height-scan grid cell of width res."""
    phase = (float(edge_x) - float(x_m)) % float(res)
    if phase < 1e-9 or abs(phase - res) < 1e-9:
        return 0.0
    return float(phase)


def classify_contact(
    c_pos,
    normal_out,
    normal_force: float,
    step_edge_x: float = STEP1_EDGE_X,
    step_h: float = 0.12,
    travel_axis=(1.0, 0.0, 0.0),
) -> dict:
    """Classify a single wheel-terrain contact per consensus §4.1 & §8.2."""
    pos = np.asarray(c_pos, dtype=np.float64)
    n_out = np.asarray(normal_out, dtype=np.float64)
    n_norm = float(np.linalg.norm(n_out))
    if n_norm > 1e-12:
        n_out = n_out / n_norm
    axis = np.asarray(travel_axis, dtype=np.float64)
    dot_against = float(np.dot(n_out, -axis))
    near_riser = abs(float(pos[0]) - step_edge_x) <= 0.01 and (0.005 <= float(pos[2]) <= step_h + 0.01)
    edge_zone = near_riser and float(pos[2]) >= step_h - 0.01
    force_ok = float(normal_force) > 2.0
    is_impact = bool(near_riser and dot_against > 0.7 and force_ok)
    is_tread = bool(float(pos[0]) >= step_edge_x and float(pos[2]) >= step_h - 0.01 and float(n_out[2]) > 0.7 and force_ok)
    return {
        "riser_impact": is_impact,
        "edge_contact": bool(edge_zone and force_ok),
        "tread_support": is_tread,
        "dot_against": dot_against,
    }


def classify_outcome(
    *,
    fell: bool,
    lateral_exit: bool,
    success: bool,
    riser_impacted: bool,
    approached: bool,
) -> str:
    """Assign exactly one mutually exclusive outcome label in consensus priority order."""
    if fell:
        return "fell"
    if lateral_exit:
        return "lateral_exit"
    if success:
        return "contactless_pass" if not riser_impacted else "contact_pass"
    if approached:
        return "approached_failed"
    return "not_reached"


def eval_cases(mode: str = "dev"):
    """Yield (name, direction, mu, pose, height_cm, cmd) for dev (255) or sealed (255)."""
    if mode == "dev":
        for name, mu, pose, h, cmd in v3_cases(True):
            yield name, "fwd", mu, pose, h, cmd
        for mu, h, speed, pose in itertools.product((0.4, 0.6, 1.0), (12, 16, 20), (0.4, 0.6), POSES):
            yield "stairs", "rev", mu, pose, h, (-speed, 0.0, 0.0)
    elif mode == "sealed":
        from simulation.eval_gait_v3 import FLAT

        for mu in SEALED_FRICTIONS:
            for name, pose in itertools.product(FLAT, SEALED_POSES):
                yield name, "fwd", mu, pose, 0, FLAT[name]
            for h, speed, pose in itertools.product((12, 16, 20), (0.4, 0.6), SEALED_POSES):
                yield "stairs", "fwd", mu, pose, h, (speed, 0.0, 0.0)
            for h, speed, pose in itertools.product((12, 16, 20), (0.4, 0.6), SEALED_POSES):
                yield "stairs", "rev", mu, pose, h, (-speed, 0.0, 0.0)
    else:
        raise ValueError(f"Unknown eval mode: {mode!r}")


class V4Trial:
    def __init__(
        self,
        height_cm: int,
        direction: str = "fwd",
        tread_width: float | None = None,
        initial_x_m: float = 0.0,
    ):
        self.h = height_cm / 100.0
        self.width = float(tread_width) if tread_width is not None else (0.25 if height_cm == 20 else 0.28)
        self.initial_x_m = float(initial_x_m)
        self.direction = direction
        self.lead_slice = slice(0, 2) if direction == "fwd" else slice(2, 4)
        self.trace: StanceDiagnostics | None = None
        self.passed = 0
        self.hold = 0
        self.legacy_hit: int | None = None
        self.riser_hit: int | None = None
        self.step2_riser_hit: int | None = None
        self.edge_hit: int | None = None
        self.approach_tick: int | None = None
        self.approach_wheel_slot: int | None = None
        self.cross_tick: int | None = None
        self.cross_wheel_slot: int | None = None
        self.two: float | None = None
        self.fell = False
        self.out = False
        self.back_ok = True
        self.rows = []
        self.time_hist: list[float] = []
        self.lead_pos_hist: list[np.ndarray] = []
        self.body_x_hist: list[float] = []
        self.targets_hist = []
        self.first_step_geom = None
        self.second_step_geom = None

    def _find_step_geoms(self, model):
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] != 0 or model.geom_type[gid] != mj.mjtGeom.mjGEOM_BOX:
                continue
            gx = float(model.geom_pos[gid, 0])
            if abs(gx - (STEP1_EDGE_X + self.width / 2.0)) < 1e-5:
                self.first_step_geom = gid
            elif abs(gx - (STEP1_EDGE_X + 1.5 * self.width)) < 1e-5:
                self.second_step_geom = gid

    def __call__(self, model, d, base, targets):
        if self.trace is None:
            self.trace = StanceDiagnostics(model, d, base)
            if self.h:
                self._find_step_geoms(model)
        else:
            self.trace.sample(d)
        tick = len(self.rows)
        self.time_hist.append(float(d.time))
        wheels = self.trace.wheels
        f = wheel_forces(model, d, wheels)
        pos = d.geom_xpos[wheels]
        self.fell |= bool(d.xmat[base, 8] < math.cos(0.8))
        if self.direction == "rev":
            self.back_ok &= bool(d.xmat[base, 0] < 0.0)
        shear = []
        if self.h:
            self.out |= abs(float(d.xpos[base, 1])) > 0.5
            lead_pos = np.asarray(pos[self.lead_slice], dtype=np.float64).copy()
            lead_max_slot = int(np.argmax(lead_pos[:, 0]))
            lead_max_x = float(lead_pos[lead_max_slot, 0])
            self.lead_pos_hist.append(lead_pos)
            self.body_x_hist.append(float(d.xpos[base, 0]))
            self.targets_hist.append(np.asarray(targets, dtype=np.float64).copy())
            if self.approach_tick is None and lead_max_x >= STEP1_EDGE_X - PRE_EDGE_OFFSET:
                self.approach_tick = tick
                self.approach_wheel_slot = lead_max_slot
            if self.cross_tick is None and lead_max_x >= STEP1_EDGE_X:
                self.cross_tick = tick
                self.cross_wheel_slot = lead_max_slot

            lead_geoms = set(wheels[self.lead_slice])
            wrench = np.empty(6)
            for i, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                g1, g2 = int(c.geom[0]), int(c.geom[1])
                if g2 in lead_geoms and model.geom_bodyid[g1] == 0:
                    env_g, sign = g1, 1.0
                elif g1 in lead_geoms and model.geom_bodyid[g2] == 0:
                    env_g, sign = g2, -1.0
                else:
                    continue
                if env_g == self.first_step_geom and self.legacy_hit is None:
                    self.legacy_hit = tick
                if env_g in (self.first_step_geom, self.second_step_geom):
                    mj.mj_contactForce(model, d, i, wrench)
                    n_out = sign * c.frame.reshape(3, 3)[0]
                    edge_x = STEP1_EDGE_X if env_g == self.first_step_geom else STEP1_EDGE_X + self.width
                    step_h = self.h if env_g == self.first_step_geom else 2.0 * self.h
                    cls = classify_contact(c.pos, n_out, float(wrench[0]), edge_x, step_h, (1.0, 0.0, 0.0))
                    if env_g == self.first_step_geom:
                        if cls["riser_impact"] and self.riser_hit is None:
                            self.riser_hit = tick
                        if cls["edge_contact"] and self.edge_hit is None:
                            self.edge_hit = tick
                    elif cls["riser_impact"] and self.step2_riser_hit is None:
                        self.step2_riser_hit = tick

            level = np.maximum(0, np.floor((pos[:, 0] - STEP1_EDGE_X) / self.width) + 1)
            supported = (f[:, 2] > 2) & (abs(pos[:, 2] - 0.086 - level * self.h) < min(0.45 * self.h, 0.025))
            crossed = pos[:, 0].min() >= STEP1_EDGE_X + 0.02 + self.passed * self.width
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
        self.rows.append((np.asarray(targets[12:]).copy(), shear, v[[3, 4, 2]]))

    def report(self, name: str, cmd, mu: float) -> dict:
        if self.trace.contact_mu - {mu} or (not self.fell and self.trace.contact_mu != {mu}):
            raise ValueError(f"Unexpected wheel friction {self.trace.contact_mu}")
        a = np.asarray(self.trace.samples)
        result = {
            "fell": self.fell,
            "lateral_exit": self.out,
            "final_xyz": a[-1, 1:4].tolist(),
            "peak_tilt_deg": float(a[:, 16].max()),
        }
        if self.h:
            success = bool(self.two and self.two <= 6.000001 and not self.out and not self.fell)
            if self.direction == "rev":
                success = success and self.back_ok
            outcome = classify_outcome(
                fell=self.fell,
                lateral_exit=self.out,
                success=success,
                riser_impacted=self.riser_hit is not None,
                approached=self.approach_tick is not None,
            )
            retreat_ptv = None
            cum_neg = None
            stall_steps = None
            geom_complete = False
            pre_lift_m = None
            if self.approach_tick is not None:
                t0 = self.approach_tick
                end = min(len(self.body_x_hist), t0 + 51)
                geom_complete = (len(self.body_x_hist) - t0) >= 51
                bx = np.asarray(self.body_x_hist[t0:end], dtype=np.float64)
                if bx.size >= 2:
                    peaks = np.maximum.accumulate(bx)
                    retreat_ptv = float(np.max(peaks - bx))
                    dx = np.diff(bx)
                    cum_neg = float(np.sum(np.maximum(0.0, -dx)))
                    dt = np.diff(np.asarray(self.time_hist[t0:end], dtype=np.float64))
                    dt_safe = np.where(dt > 1e-6, dt, 0.02)
                    stall_steps = int(np.sum(dx / dt_safe < 0.4 * abs(cmd[0])))
                if self.approach_wheel_slot is not None:
                    slot = self.approach_wheel_slot
                    z_win = [float(p[slot, 2]) for p in self.lead_pos_hist[max(0, t0 - 15) : t0 + 1]]
                    pre_lift_m = float(max(z_win) - 0.086)
            crossing_clearance = None
            if self.cross_tick is not None and self.cross_wheel_slot is not None:
                crossing_clearance = float(
                    self.lead_pos_hist[self.cross_tick][self.cross_wheel_slot, 2] - 0.086 - self.h
                )
            ts = lambda idx: None if idx is None else float(self.time_hist[idx])
            return dict(
                result,
                direction=self.direction,
                back_ok=self.back_ok,
                passed=self.passed,
                second_s=self.two,
                success=success,
                outcome=outcome,
                legacy_hit_s=ts(self.legacy_hit),
                riser_hit_s=ts(self.riser_hit),
                step2_riser_hit_s=ts(self.step2_riser_hit),
                edge_hit_s=ts(self.edge_hit),
                approach_s=ts(self.approach_tick),
                approach_wheel_slot=self.approach_wheel_slot,
                cross_wheel_slot=self.cross_wheel_slot,
                pre_lift_m=pre_lift_m,
                crossing_clearance_m=crossing_clearance,
                geom_window_complete=geom_complete,
                retreat_ptv_m=retreat_ptv,
                cum_neg_disp_m=cum_neg,
                stall_steps=stall_steps,
                tread_width_m=float(self.width),
                initial_edge_phase_m=edge_phase_m(self.initial_x_m),
                approach_edge_phase_m=None
                if self.approach_tick is None
                else edge_phase_m(self.body_x_hist[self.approach_tick]),
            )
        start = {"stand": 2, "push": 5}.get(name, 4) * 50 - 1
        b = a[start:]
        t = np.array([row[0] for row in self.rows[start:]])
        shear = [s for row in self.rows[start:] for s in row[1]]
        valid_slip = b[:, 17][np.isfinite(b[:, 17])]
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
        if any(cmd):
            axis = int(np.argmax(np.abs(cmd)))
            speeds = np.array([row[2][axis] for row in self.rows[49:100]])
            result.update(
                axis_speed=float(speeds.mean()),
                error=float(abs(speeds - cmd[axis]).mean() / abs(cmd[axis])),
                brake_m=float(np.linalg.norm(np.diff(a[99:200, 1:3], axis=0), axis=1).sum()),
            )
        return result


def evaluate_v4(
    policy: Path,
    mode: str = "dev",
    map_mode: str = "normal",
    checkpoint_iter: int | None = None,
):
    cfg = load_config(policy.with_suffix(".yaml"))
    meta_path = policy.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("inputs") == 342 or meta.get("contract") == "as2w-flat-57-v1":
        from deploy.common.runtime import PolicyRuntime

        rt = PolicyRuntime(policy, cfg)
        is_blind = True
        contract = meta.get("contract", "as2w-flat-57-v1")
    else:
        rt = PerceptivePolicyRuntime(policy, cfg, map_mode=map_mode)
        is_blind = bool(rt.blind)
        contract = meta.get("contract", "as2w-perceptive-716-v1")
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    for name, direction, mu, pose, h, cmd in eval_cases(mode):
        rt.reset()
        x, y, yaw = pose
        scene = stair_scene_for(h, mode)
        trial = V4Trial(
            h,
            direction=direction,
            tread_width=tread_width_for(h, mode),
            initial_x_m=x / 100.0,
        )
        init_yaw = math.radians((180.0 + yaw) if direction == "rev" else yaw)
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
                initial_yaw=init_yaw,
                observer=trial,
            )
        yield dict(
            case=[name, direction, mu, pose, h, list(cmd)],
            model=digest,
            eval_mode=mode,
            map_mode=map_mode,
            contract=contract,
            blind=is_blind,
            checkpoint_iter=checkpoint_iter,
            xml=hashlib.sha256(scene.read_bytes()).hexdigest(),
            mujoco=mj.__version__,
            **trial.report(name, cmd, mu),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dev", action="store_const", const="dev", dest="mode")
    group.add_argument("--sealed", action="store_const", const="sealed", dest="mode")
    parser.add_argument("--map-mode", choices=("normal", "zero_all", "rear_masked", "wrong", "flat_valid"), default="normal")
    parser.add_argument("--checkpoint-iter", type=int, default=None)
    parser.set_defaults(mode="dev")
    args = parser.parse_args()
    for row in evaluate_v4(
        args.policy,
        mode=args.mode,
        map_mode=args.map_mode,
        checkpoint_iter=args.checkpoint_iter,
    ):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
