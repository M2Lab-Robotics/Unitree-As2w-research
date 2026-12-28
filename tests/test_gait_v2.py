"""CPU-only unit tests for CTS v2 Stage 2 deployable full-terrain task (gait_v2)."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

import as2w
from test_all_terrain import mdp  # noqa: F401  (reuses Isaac stub setup)

torch = pytest.importorskip("torch")


@pytest.fixture
def gait_mdp(monkeypatch, mdp):
    # Ensure relative imports in gait_v2.py resolve cleanly without launching Isaac Sim.
    pkg_name = "_gait_v2_pkg"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "training/as2w_tasks/mdp")]
    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.all_terrain", mdp)

    rules_path = Path(__file__).resolve().parents[1] / "training/as2w_tasks/mdp/v2_rules.py"
    rules_spec = importlib.util.spec_from_file_location(f"{pkg_name}.v2_rules", rules_path)
    rules_mod = importlib.util.module_from_spec(rules_spec)
    sys.modules[f"{pkg_name}.v2_rules"] = rules_mod
    rules_spec.loader.exec_module(rules_mod)

    gait_path = Path(__file__).resolve().parents[1] / "training/as2w_tasks/mdp/gait_v2.py"
    gait_spec = importlib.util.spec_from_file_location(f"{pkg_name}.gait_v2", gait_path)
    gait_mod = importlib.util.module_from_spec(gait_spec)
    sys.modules[f"{pkg_name}.gait_v2"] = gait_mod
    gait_spec.loader.exec_module(gait_mod)
    return gait_mod


def _make_gait_terrain(num_envs=1000, num_cols=100, num_rows=10):
    tiles = {
        "flat": 0.30, "rough": 0.10, "slope": 0.05, "slope_inv": 0.05, "blocks": 0.10,
        "wide_stairs": 0.08, "wide_stairs_inv": 0.12, "narrow_stairs": 0.08, "narrow_stairs_inv": 0.12,
    }
    gen = NS(
        size=(10.0, 10.0), num_cols=num_cols, num_rows=num_rows, seed=42,
        sub_terrains={k: NS(proportion=v) for k, v in tiles.items()},
    )
    terrain_types = torch.div(torch.arange(num_envs), num_envs / num_cols, rounding_mode="floor").long()
    terrain_levels = torch.zeros(num_envs, dtype=torch.long)
    updates = []

    def update_env_origins(ids, promote, demote):
        updates.append((ids.clone(), promote.clone(), demote.clone()))

    terrain = NS(
        cfg=NS(terrain_generator=gen),
        terrain_types=terrain_types,
        terrain_levels=terrain_levels,
        update_env_origins=update_env_origins,
    )
    return terrain, updates


def test_gait_command_roles_and_uphill_forward_bias(gait_mdp):
    terrain, _ = _make_gait_terrain(num_envs=1000, num_cols=100)
    cfg = NS(
        standing_fraction=0.10, rel_standing_envs=0.0, uphill_forward_prob=0.80,
        ranges=NS(lin_vel_x=(-0.8, 0.8), lin_vel_y=(-0.35, 0.35), ang_vel_z=(-0.8, 0.8)),
    )
    cmd = gait_mdp.GaitCommand(cfg, NS(scene=NS(terrain=terrain)))
    cmd.device = "cpu"
    cmd.vel_command_b = torch.zeros(1000, 3)
    cmd.is_standing_env = torch.zeros(1000, dtype=torch.bool)
    assert cmd.standing_envs.sum().item() == 100
    assert (cmd.flat_envs & ~cmd.standing_envs).sum().item() == 200
    assert cmd.complex_envs.sum().item() == 700
    assert cmd.uphill_stairs.sum().item() == 240  # 12% + 12%

    torch.manual_seed(7)
    # Resample multiple times to get stable distribution on uphill stairs.
    fwd_total = 0
    non_fwd_total = 0
    for _ in range(10):
        cmd._resample_command(torch.arange(1000))
        assert (cmd.vel_command_b[cmd.standing_envs] == 0).all()
        assert (cmd.command_mode[cmd.standing_envs] == cmd.MODE_STANDING).all()
        uphill_modes = cmd.command_mode[cmd.uphill_stairs]
        fwd_total += (uphill_modes == cmd.MODE_FORWARD).sum().item()
        non_fwd_total += (uphill_modes != cmd.MODE_FORWARD).sum().item()
    fwd_ratio = fwd_total / (fwd_total + non_fwd_total)
    # Expect ~0.80 + 0.20 * 0.28 = 0.856 forward, ~14.4% non-forward/turning/stop.
    assert 0.80 < fwd_ratio < 0.90
    assert non_fwd_total > 0


def test_flat_stop_anchor_lifecycle_and_push_invalidation(gait_mdp):
    flat_envs = torch.tensor([True, True, False])
    vel_cmd = torch.zeros(3, 3)
    cmd = NS(flat_envs=flat_envs, vel_command_b=vel_cmd)
    xy = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    env = NS(
        num_envs=3, device="cpu", common_step_counter=0,
        command_manager=NS(get_term=lambda name: cmd),
        scene={"robot": NS(data=NS(root_pos_w=torch.cat([xy, torch.zeros(3, 1)], dim=1)))},
    )
    anchor = gait_mdp.FlatStopAnchor(NS(), env)

    # First 19 zero-command steps: not anchored yet -> zero penalty.
    for s in range(19):
        env.common_step_counter = s
        p = anchor(env, stop_settle_steps=20, push_settle_steps=100)
        assert (p == 0).all()
    assert not anchor.anchored.any()

    # Step 20: anchors flat zero-cmd envs (0 and 1), ignores complex env (2).
    env.common_step_counter = 19
    p = anchor(env, stop_settle_steps=20, push_settle_steps=100)
    assert anchor.anchored.tolist() == [True, True, False]
    assert (p == 0).all()

    # Drift env 0 by 0.01 m (< beta=0.02 -> quadratic) and env 1 by 0.50 m (> beta -> linear).
    # Also simulate continuous zero-cmd resampling (no reset, command stays 0): anchor stays put.
    env.scene["robot"].data.root_pos_w[0, 0] += 0.01
    env.scene["robot"].data.root_pos_w[1, 0] += 0.50
    env.scene["robot"].data.root_pos_w[2, 0] += 0.50
    env.common_step_counter = 20
    p = anchor(env, stop_settle_steps=20, push_settle_steps=100, beta=0.02, max_drift=1.0)
    assert p[0].item() == pytest.approx(0.5 * 0.01**2 / 0.02, abs=1e-6)
    assert p[1].item() == pytest.approx(0.50 - 0.01, abs=1e-6)
    assert p[2].item() == 0.0

    # Clamp max_drift at 1.0 m.
    env.scene["robot"].data.root_pos_w[1, 0] = 99.0
    p = anchor(env, stop_settle_steps=20, push_settle_steps=100, beta=0.02, max_drift=1.0)
    assert p[1].item() == pytest.approx(1.0 - 0.01, abs=1e-6)

    # Non-zero command clears env 0's anchor; push at step 25 clears env 1's anchor.
    vel_cmd[0, 0] = 0.4
    env._as2w_last_push_step = torch.tensor([-100000, 25, -100000], dtype=torch.long)
    env.common_step_counter = 25
    p = anchor(env, stop_settle_steps=20, push_settle_steps=100)
    assert anchor.anchored.tolist() == [False, False, False]
    assert (p == 0).all()

    # After 99 steps post-push, env 1 is still settling (not anchored).
    env.common_step_counter = 124
    anchor(env, stop_settle_steps=20, push_settle_steps=100)
    assert not anchor.anchored[1].item()

    # At 100 steps post-push, env 1 re-anchors at its new settled position.
    env.common_step_counter = 125
    anchor(env, stop_settle_steps=20, push_settle_steps=100)
    assert anchor.anchored[1].item()
    assert anchor.anchor_xy[1, 0].item() == pytest.approx(99.0)

    # Reset clears anchor state.
    anchor.reset(torch.tensor([1]))
    assert not anchor.anchored[1].item() and anchor.zero_ticks[1].item() == 0
    assert anchor.last_push_seen[1].item() == -100000


def test_joint_margin_gait_relaxes_only_complex_posture(gait_mdp):
    flat_envs = torch.tensor([True, False])
    cmd = NS(flat_envs=flat_envs)
    # q deviates 0.8 rad from default (exceeds soft 0.55 rad) but well inside [-2, 2] physical limits.
    q = torch.full((2, 12), 0.8)
    default = torch.zeros(2, 12)
    limits = torch.tensor([-2.0, 2.0]).repeat(2, 12, 1)
    env = NS(
        command_manager=NS(get_term=lambda name: cmd),
        scene={"robot": NS(data=NS(joint_pos=q, default_joint_pos=default, soft_joint_pos_limits=limits))},
    )
    legs = NS(joint_ids=list(range(12)))
    cost = gait_mdp.joint_margin_gait(env, legs, relax_complex=True)
    assert cost[0].item() == pytest.approx(12 * (0.8 - 0.55) ** 2, abs=1e-6)
    assert cost[1].item() == pytest.approx(0.0, abs=1e-6)


def test_gait_curriculum_signature_skip_and_distance_guard(gait_mdp):
    terrain, updates = _make_gait_terrain(num_envs=10, num_cols=10)
    # Env 0..2 flat, Env 3..9 complex.
    cmd = NS(
        flat_envs=torch.arange(10) < 3,
        standing_envs=torch.arange(10) < 1,
    )
    root_pos = torch.zeros(10, 3)
    origins = torch.zeros(10, 3)
    # Env 5 moved 1.0 m (< 1.8 m, still near center platform); env 6 moved 2.0 m (> 1.8 m).
    root_pos[5, 0] = 1.0
    root_pos[6, 0] = 2.0
    episode_sums = {
        name: torch.full((10,), 10.0 * w)
        for name, w in (("track_lin_vel_x_exp", 2.0), ("track_lin_vel_y_exp", 1.2), ("track_ang_vel_z_exp", 1.0))
    }
    env = NS(
        num_envs=10, device="cpu", common_step_counter=100, step_dt=0.02,
        max_episode_length=1000,
        reset_buf=torch.ones(10, dtype=torch.bool),
        episode_length_buf=torch.full((10,), 1000, dtype=torch.long),
        scene={"robot": NS(data=NS(root_pos_w=root_pos)), "terrain": terrain},
        command_manager=NS(get_term=lambda name: cmd),
        reward_manager=NS(
            _episode_sums=episode_sums,
            get_term_cfg=lambda name: NS(weight={"track_lin_vel_x_exp": 2.0, "track_lin_vel_y_exp": 1.2, "track_ang_vel_z_exp": 1.0}[name]),
        ),
        termination_manager=NS(terminated=torch.zeros(10, dtype=torch.bool), active_terms=()),
    )
    class Scene:
        def __init__(self):
            self.terrain = terrain
            self.env_origins = origins
            self._items = {"robot": NS(data=NS(root_pos_w=root_pos)), "terrain": terrain}

        def __getitem__(self, k):
            return self._items[k]

    env.scene = Scene()

    cur = gait_mdp.GaitCurriculum(NS(), env)
    assert cur.v2_signature["kind"] == "gait_v2"
    assert cur.randomize_initial_ep_len is True

    # skip_next_update skips exactly once after resume.
    cur.skip_next_update = True
    assert cur(env, torch.arange(10)) == {}
    assert not cur.skip_next_update
    assert len(updates) == 0

    # First real episode: tracking = 0.5 (> 0.40, < 0.68 -> no promote); bump episode_sums to 15.0*w -> tracking = 0.75.
    for k, w in (("track_lin_vel_x_exp", 2.0), ("track_lin_vel_y_exp", 1.2), ("track_ang_vel_z_exp", 1.0)):
        episode_sums[k].fill_(15.0 * w)
    cur(env, torch.arange(10))
    cur(env, torch.arange(10))
    _, promote, _ = updates[-1]
    assert not promote[5].item()  # 1.0 m < 1.8 m guard blocks promotion
    assert promote[6].item()      # 2.0 m > 1.8 m promotes after streak=2

    # Ensure cts_metrics.diagnostics works cleanly with GaitCurriculum (no pop_window / cmd.layout crash).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    from loco_rl.cts_metrics import diagnostics

    n_steps, n_envs = 4, 10
    obs = torch.zeros(n_steps, n_envs, 342)
    priv = torch.zeros(n_steps, n_envs, 255)
    net = NS(
        teacher_code=lambda c: torch.zeros(c.shape[:-1] + (32,)),
        student_encoder=lambda h: torch.zeros(h.shape[:-1] + (32,)),
        actor=lambda x: torch.zeros(x.shape[:-1] + (16,)),
    )
    buf = NS(
        observations=obs, privileged_observations=priv,
        dones=torch.zeros(n_steps, n_envs, 1),
        returns=torch.zeros(n_steps, n_envs, 1),
        values=torch.zeros(n_steps, n_envs, 1),
        teacher_mask=torch.arange(n_envs) < 7,
    )
    alg = NS(
        storage=buf, actor_critic=net, schedule="fixed", desired_kl=None,
        role_stats=torch.zeros(2, 3), failures=torch.zeros(n_steps, n_envs),
    )
    sim = NS(
        scene=NS(terrain=terrain),
        curriculum_manager=NS(cfg=NS(terrain_levels=NS(func=cur))),
        command_manager=NS(get_term=lambda name: cmd),
    )
    metrics = diagnostics(alg, sim, False, 100)
    assert "Teacher/complex_level" in metrics and "Student/complex_level" in metrics
    assert "Teacher/step/attempts" not in metrics


def test_gait_v2_experiment_config_and_cli_command():
    cfg = as2w.experiment_config("cts-v2-gait")
    assert cfg["task"] == "AS2W-CTS-V2-Gait-v0"
    assert cfg["play_task"] == "AS2W-CTS-V2-Gait-Play-v0"
    assert cfg["num_envs"] == 2048
    assert cfg["max_iterations"] == 15000
    cmd = as2w.train_command(NS(gpus=2, dual=False, num_envs=None, iterations=None, exp="cts-v2-gait"), cfg)
    assert cmd[:4] == ["bash", "training/run_distributed.sh", "--nproc", "2"]
    assert "AS2W-CTS-V2-Gait-v0" in cmd and "15000" in cmd
