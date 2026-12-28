"""Gate 1 verification suite for Perceptive CTS V4.0a (train venv + MuJoCo venv)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

try:
    import torch
except ImportError:  # pragma: no cover - .venv has MuJoCo/onnxruntime without torch
    torch = None

try:
    import mujoco as mj
except ImportError:  # pragma: no cover - .venv-train may not have MuJoCo
    mj = None


def _rays_xy():
    return torch.cartesian_prod(torch.arange(-5, 6), torch.arange(-8, 9)).flip(1).float() / 10.0


def _build_v4_alg(blind: bool = False, scan_encoder_type: str = "cnn", distributed: bool = False):
    from loco_rl.algorithms.ppo import PPO
    from loco_rl.modules.perceptive_cts_actor_critic import PerceptiveCTSActorCritic

    net = PerceptiveCTSActorCritic(
        716,
        255,
        16,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        scan_encoder_type=scan_encoder_type,
        blind=blind,
    )
    alg = PPO(
        net,
        num_mini_batches=2,
        distributed=distributed,
        mirror_rays=_rays_xy(),
        cts_mirror_coef=0.5,
        cts_mirror_distill=True,
    )
    alg.init_storage(8, 4, [716], [255], [16])
    alg.storage.teacher_mask = torch.arange(8) % 4 != 0
    return alg


def _fill_rollout(alg, valid_mode: str = "all_valid"):
    with torch.inference_mode():
        for t in range(4):
            h = torch.randn(8, 716)
            if valid_mode == "all_valid":
                h[:, 529:716] = 1.0
            elif valid_mode == "all_blind":
                h[:, 342:716] = 0.0
            else:
                h[:, 529:716] = (torch.rand(8, 187) > 0.3).float()
            c = torch.randn(8, 255)
            alg.act(h, c)
            alg.process_env_step(torch.randn(8), torch.arange(8) == t, {})
        alg.compute_returns(c)


def _gloo_worker(rank: int, url: str, blind: bool):
    import torch.distributed as dist
    from loco_rl.distributed import assert_synchronized

    torch.manual_seed(100 + rank)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        alg = _build_v4_alg(blind=blind, distributed=True)
        cnn_before = {k: v.clone() for k, v in alg.actor_critic.student_encoder.scan_encoder.state_dict().items()}
        prop_before = {k: v.clone() for k, v in alg.actor_critic.student_encoder.proprio_encoder.state_dict().items()}
        # Rank 0 receives all-blind maps; rank 1 receives all-valid maps.
        _fill_rollout(alg, valid_mode="all_blind" if rank == 0 else "all_valid")
        alg.update()
        assert_synchronized(alg.actor_critic)
        if blind:
            for k, v in alg.actor_critic.student_encoder.scan_encoder.state_dict().items():
                assert torch.equal(v, cnn_before[k]), f"Blind CNN weight changed: {k}"
        else:
            assert any(
                not torch.equal(v, cnn_before[k])
                for k, v in alg.actor_critic.student_encoder.scan_encoder.state_dict().items()
            )
        assert any(
            not torch.equal(v, prop_before[k])
            for k, v in alg.actor_critic.student_encoder.proprio_encoder.state_dict().items()
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_cnn_param_count_and_shapes():
    from loco_rl.modules.perceptive_cts_actor_critic import PerceptiveCTSActorCritic, ScanCNN

    cnn = ScanCNN(64, "elu")
    assert sum(p.numel() for p in cnn.parameters()) == 44976
    net = PerceptiveCTSActorCritic(716, 255, 16, actor_hidden_dims=[32], critic_hidden_dims=[32])
    # Single batch [B, 716] and time-major [T, N, 716].
    assert net.student_encoder(torch.randn(5, 716)).shape == (5, 64)
    assert net.student_encoder(torch.randn(4, 3, 716)).shape == (4, 3, 64)
    # Disjoint and complete optimizer parameter sets.
    alg = _build_v4_alg(blind=False)
    ppo_set = set(alg.policy_parameters)
    est_set = set(alg.estimator.parameters())
    assert ppo_set.isdisjoint(est_set)
    assert ppo_set | est_set == set(alg.actor_critic.parameters())


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_flat_valid_vs_blind_and_blind_model_invariance():
    from loco_rl.modules.perceptive_cts_actor_critic import PerceptiveCTSActorCritic

    prop = torch.randn(2, 342)
    flat_valid = torch.cat((prop, torch.zeros(2, 187), torch.ones(2, 187)), dim=-1)
    blind_zero = torch.cat((prop, torch.zeros(2, 187), torch.zeros(2, 187)), dim=-1)
    bump = torch.zeros(2, 187)
    bump[:, 93] = 0.30
    bump_valid = torch.cat((prop, bump, torch.ones(2, 187)), dim=-1)

    # Group B (perceptive): distinguishes flat-valid (valid=1) from blind-zero (valid=0), and reacts to bump.
    net_b = PerceptiveCTSActorCritic(716, 255, 16, actor_hidden_dims=[32], critic_hidden_dims=[32], blind=False)
    net_b.eval()
    with torch.inference_mode():
        yb_flat = net_b.act_inference(flat_valid)
        yb_blind = net_b.act_inference(blind_zero)
        yb_bump = net_b.act_inference(bump_valid)
    assert not torch.allclose(yb_flat, yb_blind)
    assert not torch.allclose(yb_flat, yb_bump)

    # Group A (blind): ignores map completely (exact zero diff across all map inputs).
    net_a = PerceptiveCTSActorCritic(716, 255, 16, actor_hidden_dims=[32], critic_hidden_dims=[32], blind=True)
    net_a.eval()
    with torch.inference_mode():
        ya_flat = net_a.act_inference(flat_valid)
        ya_blind = net_a.act_inference(blind_zero)
        ya_bump = net_a.act_inference(bump_valid)
    assert torch.equal(ya_flat, ya_blind)
    assert torch.equal(ya_flat, ya_bump)


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_mirror_716_exact_coordinate_flip():
    from loco_rl.cts_mirror import Mirror

    rays = _rays_xy()
    m = Mirror(rays, "cpu")
    x = torch.randn(3, 716)
    assert torch.equal(m(m(x)), x)
    # Check single-cell height & valid index mapping k' = 17 * (10 - iy) + ix.
    idx_vec = torch.arange(716.0)
    mir = m(idx_vec)
    # Corner (ix=0, iy=0) -> k=0 maps to (ix=0, iy=10) -> k'=170.
    assert mir[342 + 0].item() == 342 + 170
    assert mir[529 + 0].item() == 529 + 170
    # Center k=93 is fixed.
    assert mir[342 + 93].item() == 342 + 93
    assert mir[529 + 93].item() == 529 + 93
    # Mirror right corner (ix=16, iy=0) -> k=16 maps to k'=186.
    assert mir[342 + 16].item() == 342 + 186
    assert mir[529 + 16].item() == 529 + 186


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_v4_gradient_isolation_and_gloo_blind_freeze(tmp_path):
    alg = _build_v4_alg(blind=False)
    net = alg.actor_critic
    h = torch.randn(8, 716)
    h[:, 529:716] = 1.0
    c = torch.randn(8, 255)
    for n in (0, 6, 8):
        mask = torch.arange(8) < n
        net.zero_grad(set_to_none=True)
        mean = net._actor_mean((h, c, mask))
        alg.mirror_loss(h, c, mask, mean).backward()
        assert all(p.grad is None for p in net.student_encoder.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.teacher_encoder.parameters()) == bool(n)
    saved = {k: v.clone() for k, v in net.state_dict().items()}
    _fill_rollout(alg, valid_mode="all_valid")
    alg._fit_student()
    changed_roots = {k.split(".")[0] for k, v in net.state_dict().items() if not torch.equal(v, saved[k])}
    assert changed_roots == {"student_encoder"}

    # Dual-rank Gloo: rank 0 all-blind, rank 1 all-valid.
    for is_blind in (True, False):
        url = (tmp_path / f"dist_{int(is_blind)}").as_uri()
        torch.multiprocessing.spawn(_gloo_worker, args=(url, is_blind), nprocs=2)


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_bidir_and_downhill_rules_and_ray_valid():
    import runpy
    from loco_rl.gait_budget import V4Budget

    ns = runpy.run_path(str(ROOT / "training/as2w_tasks/mdp/gait_v4_rules.py"))
    BidirStairWindow = ns["BidirStairWindow"]
    costs_v4 = ns["costs_v4"]
    height_valid_from_rays = ns["height_valid_from_rays"]

    budget = V4Budget(".", 0, "cpu", warmup=1000, target_iterations=15000)
    assert budget.remaining(0, 15000) == 15000
    assert budget.remaining(1500, 15000) == 13500
    assert budget.remaining(15000, 15000) == 0

    # Ray finiteness BEFORE clipping: NaN/Inf must become height=0, valid=0; flat 0.4 m gives height=0, valid=1.
    rays_z = torch.zeros(1, 187)
    rays_z[0, 5] = float("nan")
    rays_z[0, 6] = float("inf")
    rays_z[0, 7] = -0.2  # base_z=0.4 -> raw=0.2
    hv = height_valid_from_rays(torch.tensor([[0.4]]), rays_z)
    assert hv.shape == (1, 374)
    assert hv[0, 0].item() == 0.0 and hv[0, 187].item() == 1.0
    assert hv[0, 5].item() == 0.0 and hv[0, 187 + 5].item() == 0.0
    assert hv[0, 6].item() == 0.0 and hv[0, 187 + 6].item() == 0.0
    assert math.isclose(hv[0, 7].item(), 0.2, abs_tol=1e-6) and hv[0, 187 + 7].item() == 1.0

    terrain = SimpleNamespace(terrain_types=torch.tensor([68, 68, 10]))
    win = BidirStairWindow(terrain)
    ids = torch.arange(3)
    axis = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    # Env 0: uphill fwd, Env 1: uphill rev, Env 2: convex downhill (positive origin_z).
    origin_z = torch.tensor([-1.32, -1.32, 1.32])
    win.reset(
        ids,
        torch.tensor([True, True, True]),
        axis,
        origin_z,
        dir_sign=torch.tensor([1.0, -1.0, 1.0]),
        ascent_sign=torch.tensor([1.0, 1.0, -1.0]),
    )
    assert torch.all(win.height > 0)
    assert torch.allclose(win.height, torch.tensor([0.12, 0.12, 0.12]), atol=1e-5)
    lead = win.leading_indices()
    assert lead[0].tolist() == [0, 1] and lead[1].tolist() == [2, 3]

    # Reverse heading alignment: forward=(-1,0) with dir_sign=-1 aligns perfectly with axis=(1,0) => align=0!
    win.first[:] = 1
    win.ticks[:] = 5
    fwd_vec = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]])
    align, stall, *_ = costs_v4(
        win,
        torch.tensor([True, True, True]),
        torch.zeros(3, dtype=torch.bool),
        torch.zeros(3, 2),
        fwd_vec,
        torch.zeros(3, 2),
        torch.tensor([0.6, 0.6, 0.6]),
        torch.zeros(3),
        torch.zeros(3, 12),
        torch.zeros(3, dtype=torch.bool),
    )
    assert align[0].item() == 0.0 and align[1].item() == 0.0
    # Positive speed magnitude 0.6 ensures stationary robot gets nonzero stall penalty in both fwd & rev!
    assert stall[0].item() > 0.0 and stall[1].item() > 0.0
    # Downhill env disables uphill stall penalty.
    assert stall[2].item() == 0.0


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_v4_export_parity_and_legacy_rejection(tmp_path):
    from deploy.common.config import load_config
    from deploy.common.runtime import PolicyRuntime
    from loco_rl.modules.perceptive_cts_actor_critic import PerceptiveCTSActorCritic

    for blind in (False, True):
        net = PerceptiveCTSActorCritic(
            716,
            255,
            16,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            scan_encoder_type="cnn",
            blind=blind,
        )
        ckpt = tmp_path / f"model_{int(blind)}.pt"
        out = tmp_path / f"v4_{int(blind)}" / "policy.onnx"
        torch.save(
            {
                "model_state_dict": net.state_dict(),
                "cts_norm": "l2",
                "v4_contract": "as2w-perceptive-716-v1",
                "v4_blind": blind,
                "v4_scan_encoder": "cnn",
                "v4_latent_dim": 64,
                "v4_grid_ordering": "xy",
            },
            ckpt,
        )
        subprocess.run(
            [
                sys.executable,
                "training/scripts/export_policy.py",
                str(ckpt),
                "--output",
                str(out),
                "--config",
                "deploy/configs/as2w.yaml",
            ],
            cwd=ROOT,
            check=True,
        )
        meta = json.loads(out.with_suffix(".json").read_text())
        assert meta["contract"] == "as2w-perceptive-716-v1"
        assert meta["inputs"] == 716 and meta["blind"] is blind
        # Legacy 342-dim runtime must reject V4 bundles untouched.
        with pytest.raises(ValueError):
            PolicyRuntime(out, load_config())


@pytest.mark.skipif(mj is None, reason="requires mujoco (.venv)")
def test_mujoco_scanner_four_poses_and_stair_accuracy():
    from deploy.common.config import load_config
    from simulation.mujoco_scanner import MuJoCoHeightScanner, grid_xy, mirror_scan_indices
    from simulation.runner import load_scene

    cfg = load_config()
    model, data = load_scene(dict(cfg, initial_base_position=[1.2, 0.0, 0.60]), ROOT / "as2w_model/stairs_12cm.xml")
    scanner = MuJoCoHeightScanner(model)
    xy = grid_xy()
    perm = mirror_scan_indices()
    assert np.allclose(xy[perm, 0], xy[:, 0])
    assert np.allclose(xy[perm, 1], -xy[:, 1])
    assert perm[93] == 93

    qadr = int(model.joint("root").qposadr[0])
    poses = [
        (0.0, 0.0, 0.0),      # stand
        (0.0, 0.3, 0.0),      # pitch
        (0.25, -0.2, 0.0),    # roll/lift
        (0.0, 0.0, math.pi / 2),  # yaw 90 deg
    ]
    for roll, pitch, yaw in poses:
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        data.qpos[qadr + 3 : qadr + 7] = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
        mj.mj_forward(model, data)
        h, v, bad = scanner.scan_world(data)
        assert bad == 0
        assert (v == 1.0).all()
        assert np.isfinite(h).all()

    # Exact analytical stair interior check at yaw=0.
    data.qpos[qadr : qadr + 3] = [1.20, 0.0, 0.60]
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mj.mj_forward(model, data)
    h, v, _ = scanner.scan_world(data)
    for k, (lx, ly) in enumerate(xy):
        wx = 1.20 + lx
        # Skip exact vertical riser boundaries (within 1 mm of edge).
        if wx < 1.124:
            z_true = 0.0
        elif abs((wx - 1.125) / 0.28 - round((wx - 1.125) / 0.28)) * 0.28 < 0.002:
            continue
        else:
            step = math.floor((wx - 1.125) / 0.28) + 1
            z_true = min(11, max(0, step)) * 0.12
        expected = np.clip(0.60 - z_true - 0.40, -1.0, 1.0)
        assert math.isclose(float(h[k]), float(expected), abs_tol=1e-5), f"k={k} wx={wx} got {h[k]} exp {expected}"


@pytest.mark.skipif(mj is None, reason="requires mujoco (.venv)")
def test_contact_calibration_and_six_class_outcomes():
    from simulation.eval_gait_v4 import classify_contact, classify_outcome

    # Pure tread support (horizontal top face).
    tread = classify_contact((1.20, 0.0, 0.12), (0.0, 0.0, 1.0), 30.0, 1.125, 0.12)
    assert not tread["riser_impact"] and tread["tread_support"]
    # Pure riser impact (vertical front wall).
    riser = classify_contact((1.125, 0.0, 0.06), (-1.0, 0.0, 0.0), 15.0, 1.125, 0.12)
    assert riser["riser_impact"] and not riser["tread_support"]
    # Nosing edge angles: 30 deg -> cos=0.866 > 0.7 (impact); 45 deg -> cos=0.707 > 0.7 (impact); 60 deg -> cos=0.5 < 0.7 (not impact).
    for deg, expect in ((30.0, True), (45.0, True), (60.0, False)):
        th = math.radians(deg)
        c = classify_contact((1.125, 0.0, 0.12), (-math.cos(th), 0.0, math.sin(th)), 10.0, 1.125, 0.12)
        assert c["riser_impact"] is expect

    # Mutually exclusive outcome priority order.
    assert classify_outcome(fell=True, lateral_exit=True, success=True, riser_impacted=True, approached=True) == "fell"
    assert classify_outcome(fell=False, lateral_exit=True, success=True, riser_impacted=False, approached=True) == "lateral_exit"
    assert classify_outcome(fell=False, lateral_exit=False, success=True, riser_impacted=False, approached=True) == "contactless_pass"
    assert classify_outcome(fell=False, lateral_exit=False, success=True, riser_impacted=True, approached=True) == "contact_pass"
    assert classify_outcome(fell=False, lateral_exit=False, success=False, riser_impacted=False, approached=True) == "approached_failed"
    assert classify_outcome(fell=False, lateral_exit=False, success=False, riser_impacted=False, approached=False) == "not_reached"


def _make_v4_rows(
    *,
    mode: str = "dev",
    model_id: str = "m1",
    blind: bool = False,
    map_mode: str = "normal",
    checkpoint_iter: int | None = 9000,
    fwd_12_16_ok: int = 60,
    rev_12_ok: int = 20,
    rev_16_ok: int = 8,
    fwd_20_ok: int = 18,
    rev_20_ok: int = 4,
    retreat_ptv_m: float = 0.02,
    drift: float = 0.03,
    lat_err: float = 0.10,
):
    from simulation.eval_gait_v4 import eval_cases

    rows = []
    seen = {"fwd_12_16": 0, "rev_12": 0, "rev_16": 0, "fwd_20": 0, "rev_20": 0}
    for name, direction, mu, pose, h, cmd in eval_cases(mode):
        case = [name, direction, mu, list(pose), h, list(cmd)]
        row = {
            "case": case,
            "model": model_id,
            "eval_mode": mode,
            "map_mode": map_mode,
            "blind": blind,
            "checkpoint_iter": checkpoint_iter,
            "xml": f"xml_{h}",
            "mujoco": "test",
            "fell": False,
            "lateral_exit": False,
            "final_xyz": [0.0, 0.0, 0.5],
            "peak_tilt_deg": 5.0,
        }
        if h:
            if direction == "fwd" and h in (12, 16):
                ok = seen["fwd_12_16"] < fwd_12_16_ok
                seen["fwd_12_16"] += 1
            elif direction == "rev" and h == 12:
                ok = seen["rev_12"] < rev_12_ok
                seen["rev_12"] += 1
            elif direction == "rev" and h == 16:
                ok = seen["rev_16"] < rev_16_ok
                seen["rev_16"] += 1
            elif direction == "fwd" and h == 20:
                ok = seen["fwd_20"] < fwd_20_ok
                seen["fwd_20"] += 1
            else:
                ok = seen["rev_20"] < rev_20_ok
                seen["rev_20"] += 1
            row.update(
                direction=direction,
                back_ok=True,
                passed=2 if ok else 0,
                second_s=3.0 if ok else None,
                success=ok,
                outcome="contactless_pass" if ok else "approached_failed",
                geom_window_complete=True,
                retreat_ptv_m=retreat_ptv_m,
            )
        else:
            row.update(drift=drift, speed=0.01, yaw=0.01, span_ptp=[0.01, 0.01], slip=0.01)
            if any(cmd):
                row.update(axis_speed=0.3, error=lat_err if name == "lateral" else 0.05, brake_m=0.05)
        rows.append(row)
    return rows


@pytest.mark.skipif(mj is None, reason="requires mujoco (.venv)")
def test_v4_grid_validation_and_selection_rules():
    from simulation.gait_selection import (
        check_v4_retention,
        compare_v4_pair,
        rank_v4_dev,
        read_v4_grid,
    )

    blind_rows = _make_v4_rows(model_id="a", blind=True, checkpoint_iter=9000, fwd_20_ok=10, retreat_ptv_m=0.04)
    perc_rows = _make_v4_rows(model_id="b", blind=False, checkpoint_iter=9000, fwd_20_ok=16, retreat_ptv_m=0.02)
    assert len(read_v4_grid(blind_rows, mode="dev")) == 255
    cmp_ok = compare_v4_pair(blind_rows, perc_rows, mode="dev", require_same_step=True)
    assert cmp_ok["perception_gain"] is True
    assert cmp_ok["gain_20cm"] is True
    assert cmp_ok["gain_retreat"] is True
    assert cmp_ok["checkpoint_iters"] == [9000, 9000]

    # Adversarial P1-1: 3 duplicate rows must be rejected.
    dup3 = [dict(blind_rows[0]) for _ in range(3)]
    dup3_b = [dict(perc_rows[0]) for _ in range(3)]
    with pytest.raises(ValueError):
        compare_v4_pair(dup3, dup3_b)

    # Adversarial P1-1: wrong blind role flags (swapped or identical).
    with pytest.raises(ValueError):
        compare_v4_pair(perc_rows, blind_rows)
    with pytest.raises(ValueError):
        compare_v4_pair(blind_rows, _make_v4_rows(model_id="b2", blind=True, checkpoint_iter=9000))

    # Adversarial P1-1: mismatched or missing checkpoint_iter for same-step comparison.
    perc_11k = _make_v4_rows(model_id="b", blind=False, checkpoint_iter=11000, fwd_20_ok=16)
    with pytest.raises(ValueError):
        compare_v4_pair(blind_rows, perc_11k, require_same_step=True)
    assert compare_v4_pair(blind_rows, perc_11k, require_same_step=False)["perception_gain"] is True
    perc_none = _make_v4_rows(model_id="b", blind=False, checkpoint_iter=None, fwd_20_ok=16)
    with pytest.raises(ValueError):
        compare_v4_pair(blind_rows, perc_none, require_same_step=True)

    # Adversarial P1-1: wrong map_mode must be rejected.
    perc_wrong_map = _make_v4_rows(model_id="b", blind=False, map_mode="wrong", checkpoint_iter=9000)
    with pytest.raises(ValueError):
        compare_v4_pair(blind_rows, perc_wrong_map)

    # Retention & dev ranking.
    base_9000 = _make_v4_rows(model_id="v31", blind=True, checkpoint_iter=9000, fwd_12_16_ok=59, rev_12_ok=20, rev_16_ok=8, drift=0.05, lat_err=0.15)
    ret_pass = check_v4_retention(perc_rows, base_9000, mode="dev")
    assert ret_pass["passed"] is True
    weak = _make_v4_rows(model_id="weak", blind=False, checkpoint_iter=9000, fwd_12_16_ok=58, rev_12_ok=19, rev_16_ok=8, drift=0.05, lat_err=0.15)
    ret_fail = check_v4_retention(weak, base_9000, mode="dev")
    assert ret_fail["passed"] is False and not ret_fail["gates"]["fwd_12_16"] and not ret_fail["gates"]["rev_12"]
    assert rank_v4_dev(perc_rows, 9000) < rank_v4_dev(weak, 9000)


@pytest.mark.skipif(mj is None, reason="requires mujoco (.venv)")
def test_sealed_eval_grid_and_stair_xmls():
    from simulation.eval_gait_v4 import SEALED_POSES, STEP1_EDGE_X, edge_phase_m, eval_cases, stair_scene_for, tread_width_for

    cases = list(eval_cases("sealed"))
    assert len(cases) == 255
    case_keys = [json.dumps(c) for c in cases]
    assert len(set(case_keys)) == 255

    phases = {round(edge_phase_m(x_cm / 100.0), 6) for x_cm, _, _ in SEALED_POSES}
    assert {0.0, 0.025, 0.05, 0.075}.issubset(phases)

    expected_treads = {12: 0.34, 16: 0.34, 20: 0.30}
    for h, tread in expected_treads.items():
        assert math.isclose(tread_width_for(h, "sealed"), tread, abs_tol=1e-9)
        scene = stair_scene_for(h, "sealed")
        assert scene.name == f"stairs_{h}cm_sealed.xml"
        model = mj.MjModel.from_xml_path(str(scene))
        boxes = [
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == 0 and model.geom_type[gid] == mj.mjtGeom.mjGEOM_BOX
        ]
        assert len(boxes) == 25
        first = boxes[0]
        half_x, _, half_z = model.geom_size[first]
        assert math.isclose(float(2.0 * half_x), tread, abs_tol=1e-6)
        assert math.isclose(float(2.0 * half_z), h / 100.0, abs_tol=1e-6)
        assert math.isclose(float(model.geom_pos[first, 0] - half_x), STEP1_EDGE_X, abs_tol=1e-6)


@pytest.mark.skipif(mj is None, reason="requires mujoco (.venv)")
def test_crossing_clearance_locks_first_wheel_and_timing(monkeypatch):
    import simulation.eval_gait_v4 as ev

    monkeypatch.setattr(ev, "wheel_forces", lambda model, d, wheels: np.zeros((4, 3)))
    monkeypatch.setattr(ev, "base_body_velocity", lambda model, d, base: np.zeros(6))

    def _run_synthetic(n_ticks: int):
        trial = ev.V4Trial(12, direction="fwd", tread_width=0.34, initial_x_m=0.0)
        trial.trace = SimpleNamespace(
            wheels=[0, 1, 2, 3],
            contact_mu={0.6},
            samples=np.zeros((n_ticks, 18), dtype=np.float64),
            sample=lambda d: None,
        )
        fake_model = SimpleNamespace(ngeom=0, geom_bodyid=[], geom_type=[], geom_pos=[])
        for k in range(n_ticks):
            t = (k + 1) * 0.02  # first observer call is at sim time 0.02 s
            geom_xpos = np.zeros((4, 3), dtype=np.float64)
            # Wheel 1 crosses STEP1_EDGE_X first at z=0.22; wheel 0 trails behind at z=0.35.
            geom_xpos[0] = [1.05, 0.2, 0.35]
            geom_xpos[1] = [1.13, -0.2, 0.22]
            geom_xpos[2:] = [0.60, 0.0, 0.086]
            xmat = np.zeros((1, 9), dtype=np.float64)
            xmat[0, 0] = 1.0
            xmat[0, 8] = 1.0
            xpos = np.zeros((1, 3), dtype=np.float64)
            xpos[0, 0] = 0.80 + 0.01 * k
            d = SimpleNamespace(
                time=t,
                geom_xpos=geom_xpos,
                xmat=xmat,
                xpos=xpos,
                contact=[],
            )
            trial(fake_model, d, 0, np.zeros(16))
        return trial.report("stairs", (0.4, 0.0, 0.0), 0.6)

    rep50 = _run_synthetic(50)
    assert rep50["approach_wheel_slot"] == 1
    assert rep50["cross_wheel_slot"] == 1
    assert math.isclose(rep50["crossing_clearance_m"], 0.22 - 0.086 - 0.12, abs_tol=1e-6)
    assert math.isclose(rep50["approach_s"], 0.02, abs_tol=1e-9)
    assert rep50["geom_window_complete"] is False
    assert math.isclose(rep50["tread_width_m"], 0.34, abs_tol=1e-9)
    assert math.isclose(rep50["initial_edge_phase_m"], 0.025, abs_tol=1e-9)

    rep51 = _run_synthetic(51)
    assert rep51["geom_window_complete"] is True
    assert math.isclose(rep51["crossing_clearance_m"], 0.014, abs_tol=1e-6)


@pytest.mark.skipif(torch is None, reason="requires torch (.venv-train)")
def test_play_env_cfg_disables_observation_corruption(monkeypatch):
    import importlib.util
    import types

    def _configclass(cls):
        return cls

    class _ObsGroup:
        def __init__(self):
            self.enable_corruption = True

    class _RoughObs:
        def __init__(self):
            self.policy = _ObsGroup()

    class _BasePlayCfg:
        def __init__(self):
            self.observations = _RoughObs()
            self.scene = SimpleNamespace(height_scanner=SimpleNamespace(pattern_cfg=SimpleNamespace(ordering="yx")))
            self.commands = SimpleNamespace(base_velocity=SimpleNamespace(class_type=None))
            self.curriculum = SimpleNamespace(terrain_levels=SimpleNamespace(func=None))
            self.events = SimpleNamespace(reset_window=SimpleNamespace(func=None, params={}))
            self.rewards = SimpleNamespace(
                **{
                    k: SimpleNamespace(func=None, params={})
                    for k in (
                        "track_ang_vel_z_exp",
                        "flat_stop_anchor",
                        "stop_pose",
                        "stop_target",
                        "stop_slip",
                        "step_pass",
                        "step_stall",
                        "step_spin",
                        "step_align",
                        "step_pitch",
                        "stop_leg_vel",
                    )
                }
            )

        def __post_init__(self):
            # Parent play cfg disables corruption before GaitV4PlayEnvCfg calls configure(self).
            self.observations.policy.enable_corruption = False

    fake_pkg = types.ModuleType("as2w_tasks.config.as2w")
    fake_pkg.__path__ = []
    fake_gait_v4 = SimpleNamespace(
        scan_observation=lambda *a, **kw: None,
        Command=object,
        Curriculum=object,
        reset_window=lambda *a, **kw: None,
        components=lambda *a, **kw: None,
    )
    fake_mods = {
        "isaaclab": types.ModuleType("isaaclab"),
        "isaaclab.managers": types.SimpleNamespace(ObservationGroupCfg=object, ObservationTermCfg=lambda **kw: kw),
        "isaaclab.utils": types.SimpleNamespace(configclass=_configclass),
        "as2w_tasks.mdp": types.SimpleNamespace(gait_v4=fake_gait_v4),
        "as2w_tasks.config.as2w": fake_pkg,
        "as2w_tasks.config.as2w.gait_v3_1_cfg": types.SimpleNamespace(
            GaitV31EnvCfg=_BasePlayCfg,
            GaitV31PlayEnvCfg=_BasePlayCfg,
        ),
        "as2w_tasks.config.as2w.rough_cfg": types.SimpleNamespace(RoughObservations=_RoughObs),
    }
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location(
        "as2w_tasks.config.as2w.gait_v4_cfg_test",
        ROOT / "training/as2w_tasks/config/as2w/gait_v4_cfg.py",
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "as2w_tasks.config.as2w"
    spec.loader.exec_module(mod)

    cfg = mod.GaitV4PlayEnvCfg()
    cfg.__post_init__()
    assert cfg.observations.policy.enable_corruption is False
    assert cfg.observations.scan.enable_corruption is False


@pytest.mark.skipif(mj is None, reason="requires mujoco (.venv)")
def test_manage_gait_v4_dev_selection_and_1499(tmp_path):
    from simulation.manage_gait_v4 import SELECTION_SCHEDULE, select_best_dev

    assert SELECTION_SCHEDULE == (6000, 9000, 11000, 12500, 14000, 14999)

    def _write_dev(run: Path, it: int, **kwargs):
        out = run / "evaluation" / str(it) / "dev_normal.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = _make_v4_rows(model_id=f"m{it}", blind=False, checkpoint_iter=it, **kwargs)
        out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    # Full schedule: 12500 wins on rev_12_16 / 20cm.
    full_run = tmp_path / "full"
    for it in SELECTION_SCHEDULE:
        _write_dev(full_run, it, fwd_12_16_ok=59, rev_12_ok=20, rev_16_ok=8, fwd_20_ok=14 if it != 12500 else 22)
    sel = select_best_dev(full_run)
    assert sel["schedule_complete"] is True
    assert sel["best_iter"] == 12500
    assert (full_run / "dev_selection.json").exists()

    # Short 1500-iter run ending at model_1499.pt.
    short_run = tmp_path / "short1500"
    _write_dev(short_run, 1499, fwd_12_16_ok=40, rev_12_ok=5, rev_16_ok=1, fwd_20_ok=3)
    sel_short = select_best_dev(short_run)
    assert sel_short["schedule_complete"] is False
    assert sel_short["candidates"] == [1499]
    assert sel_short["best_iter"] == 1499
