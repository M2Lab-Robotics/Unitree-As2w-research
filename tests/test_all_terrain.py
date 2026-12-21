"""Exercise command balance and terrain progression on CPU without the Isaac engine."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def mdp(monkeypatch):
    class UniformCommand:
        def __init__(self, cfg, env):
            self.cfg = cfg

        def _resample_command(self, ids):
            for axis, limits in enumerate((self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y,
                                           self.cfg.ranges.ang_vel_z)):
                self.vel_command_b[ids, axis] = torch.empty(len(ids)).uniform_(*limits)
            self.is_standing_env[ids] = torch.rand(len(ids)) < self.cfg.rel_standing_envs

        def _update_metrics(self):
            pass

    class ManagerTerm:
        def __init__(self, cfg, env):
            pass

    for name, attrs in {
        "isaaclab.envs.mdp.commands": dict(UniformVelocityCommand=UniformCommand, UniformVelocityCommandCfg=object),
        "isaaclab.managers": dict(ManagerTermBase=ManagerTerm),
        "isaaclab.utils": dict(configclass=lambda cls: cls),
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "training/as2w_tasks/mdp/all_terrain.py"
    spec = importlib.util.spec_from_file_location("all_terrain_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_roles_match_terrain_columns_on_each_gpu(mdp):
    generator = NS(num_cols=100, sub_terrains={"flat": NS(proportion=.45), "rough": NS(proportion=.55)})
    terrain = NS(cfg=NS(terrain_generator=generator),
                 terrain_types=torch.div(torch.arange(1024), 1024 / 100, rounding_mode="floor").long())
    env = NS(scene=NS(terrain=terrain))
    command = mdp.BalancedVelocityCommand(NS(standing_fraction=.15), env)
    assert command.standing_envs.sum() == 154
    assert (command.flat_envs & ~command.standing_envs).sum() == 307
    assert (~command.flat_envs).sum() == 563


def test_flat_posture_and_standing_penalties_do_not_constrain_complex_terrain(mdp):
    roles = NS(standing_envs=torch.tensor([True, False, False]), flat_envs=torch.tensor([True, True, False]))
    robot = NS(joint_pos=torch.ones(3, 2), default_joint_pos=torch.zeros(3, 2),
               projected_gravity_b=torch.tensor([[.2, .1, -.97]]).repeat(3, 1),
               root_lin_vel_b=torch.ones(3, 3), root_ang_vel_b=torch.ones(3, 3),
               joint_vel=torch.ones(3, 2))
    env = NS(scene={"robot": NS(data=robot)}, command_manager=NS(get_term=lambda name: roles))
    torch.testing.assert_close(mdp.role_posture_l2(env, NS(joint_ids=[0, 1])), torch.tensor([2., .7, 0.]))
    torch.testing.assert_close(mdp.flat_upright_l2(env), torch.tensor([.05, .05, 0.]))
    torch.testing.assert_close(mdp.standing_motion_l2(env, NS(joint_ids=[0, 1])), torch.tensor([3.77, 0., 0.]))


def test_resampling_trains_reverse_lateral_turning_standing_and_preserves_other_envs(mdp):
    torch.manual_seed(42)
    count = 20000
    command = object.__new__(mdp.BalancedVelocityCommand)
    command.device = "cpu"
    command.cfg = NS(ranges=NS(lin_vel_x=(-0.8, 0.8), lin_vel_y=(-0.35, 0.35), ang_vel_z=(-0.8, 0.8)),
                     rel_standing_envs=0.)
    command.vel_command_b = torch.full((count + 1, 3), 9.)
    command.is_standing_env = torch.zeros(count + 1, dtype=torch.bool)
    command.standing_envs = torch.arange(count + 1) < count * .15
    command.command_mode = torch.full((count + 1,), -1, dtype=torch.long)
    command._resample_command(torch.arange(count))
    cmd = command.vel_command_b[:count]
    modes = command.command_mode[:count]
    pure_x = (cmd[:, 1:] == 0).all(1)
    forward, reverse = pure_x & (cmd[:, 0] > 0), pure_x & (cmd[:, 0] < 0)
    lateral = (cmd[:, 0] == 0) & (cmd[:, 1] != 0) & (cmd[:, 2] == 0)
    turning = (cmd[:, :2] == 0).all(1) & (cmd[:, 2] != 0)
    standing = (modes == mdp.BalancedVelocityCommand.MODE_STANDING)
    stop = (modes == mdp.BalancedVelocityCommand.MODE_STOP)
    for mask, probability in ((forward, 0.238), (reverse, 0.238), (lateral, 0.119),
                              (turning, 0.119), (stop, 0.051), (standing, 0.15)):
        assert abs(mask.float().mean().item() - probability) < 0.015
    assert cmd[forward, 0].abs().min() >= 0.20 - 1e-6
    assert cmd[reverse, 0].abs().min() >= 0.20 - 1e-6
    assert cmd[lateral, 1].abs().min() >= 0.25 * 0.35 - 1e-6
    assert cmd[turning, 2].abs().min() >= 0.25 * 0.8 - 1e-6
    assert not cmd[stop].any()
    assert (cmd.abs() <= torch.tensor([0.8, 0.35, 0.8])).all()
    assert not cmd[:3000].any()
    command._resample_command(torch.arange(3000))
    assert not command.vel_command_b[:3000].any()  # standing role persists across every resample
    assert (command.command_mode[:3000] == mdp.BalancedVelocityCommand.MODE_STANDING).all()
    torch.testing.assert_close(command.vel_command_b[-1], torch.full((3,), 9.))
    command._resample_command(torch.tensor([], dtype=torch.long))
    torch.testing.assert_close(command.vel_command_b[-1], torch.full((3,), 9.))


def test_curriculum_promotes_oob_complex_and_reports_per_group_metrics(mdp):
    calls = []
    gen = NS(num_cols=100, sub_terrains={
        "flat": NS(proportion=0.45),
        "rough": NS(proportion=0.30),
        "wide_stairs": NS(proportion=0.25),
    })
    terrain = NS(
        cfg=NS(terrain_generator=gen),
        terrain_levels=torch.zeros(5, dtype=torch.long),
        terrain_types=torch.tensor([0, 20, 50, 80, 90], dtype=torch.long),
        update_env_origins=lambda *args: calls.append(tuple(x.clone() for x in args)),
    )
    names = ("track_lin_vel_x_exp", "track_lin_vel_y_exp", "track_ang_vel_z_exp")
    # 0: standing (never promote), 1: flat_moving (never promote),
    # 2: complex good reverse full ep, 3: complex good OOB after 5s, 4: complex failed.
    roles = NS(
        standing_envs=torch.tensor([True, False, False, False, False]),
        flat_envs=torch.tensor([True, True, False, False, False]),
        command_mode=torch.tensor([
            mdp.BalancedVelocityCommand.MODE_STANDING,
            mdp.BalancedVelocityCommand.MODE_FORWARD,
            mdp.BalancedVelocityCommand.MODE_REVERSE,
            mdp.BalancedVelocityCommand.MODE_LATERAL,
            mdp.BalancedVelocityCommand.MODE_TURNING,
        ], dtype=torch.long),
    )
    robot = NS(data=NS(root_pos_w=torch.tensor([
        [0., 0., 0.], [3., 0., 0.], [-2., 0., 0.], [0., 0.1, 0.], [1., 0., 0.],
    ])))

    class Scene(dict):
        pass

    scene = Scene(robot=robot)
    scene.terrain, scene.env_origins = terrain, torch.zeros(5, 3)
    oob = torch.tensor([False, True, False, True, False])
    ep_len = torch.tensor([1000, 300, 1000, 250, 1000])
    duration = ep_len.float() * 0.02
    # tracking ratios: [0.9, 0.9, 0.9, 0.9, 0.2]
    track_vals = torch.tensor([0.9, 0.9, 0.9, 0.9, 0.2]) * (duration * 2.0)
    term_mgr = NS(
        terminated=torch.tensor([False, False, False, False, True]),
        active_terms=("terrain_out_of_bounds",),
        get_term=lambda name: oob,
    )
    env = NS(
        num_envs=5, device="cpu", scene=scene, common_step_counter=1,
        reset_buf=torch.ones(5, dtype=torch.bool),
        episode_length_buf=ep_len, step_dt=0.02, max_episode_length=1000,
        command_manager=NS(get_term=lambda name: roles),
        termination_manager=term_mgr,
        reward_manager=NS(
            get_term_cfg=lambda name: NS(weight=2.),
            _episode_sums={name: track_vals.clone() for name in names},
        ),
    )
    curriculum = mdp.TrackingTerrainCurriculum(None, env)
    metrics = curriculum(env, torch.arange(5))
    assert not calls[-1][1].any()  # two good episodes are required
    metrics = curriculum(env, torch.arange(5))
    assert calls[-1][1].tolist() == [False, False, True, True, False]
    assert calls[-1][2].tolist() == [False, False, False, False, True]
    assert curriculum.streak.tolist() == [0, 0, 0, 0, 0]
    expected_keys = {
        "complex_level", "level/rough", "level/wide_stairs",
        "tracking/standing", "tracking/flat_moving", "tracking/complex",
        "tracking/forward", "tracking/reverse", "tracking/lateral",
        "tracking/turning", "tracking/combined", "fail_rate/complex",
    }
    assert expected_keys.issubset(metrics.keys())
    assert all(torch.isfinite(v) for v in metrics.values())
    curriculum(env, torch.arange(5), advance=False)
    assert len(calls) == 2


def test_tile_timeout_is_symmetric_for_forward_reverse_and_lateral_motion(mdp):
    class Scene(dict):
        pass
    scene = Scene(robot=NS(data=NS(root_pos_w=torch.tensor([
        [3.6, 0., 0.], [-3.6, 0., 0.], [0., -3.6, 0.], [0., 3.6, 0.], [0., 0., 0.]]))))
    scene.env_origins = torch.zeros(5, 3)
    scene.terrain = NS(cfg=NS(terrain_generator=NS(size=(8., 8.))))
    assert mdp.tile_out_of_bounds(NS(scene=scene)).tolist() == [True, True, True, True, False]


def test_play_mode_zero_standing_fraction_moves_single_env(mdp):
    generator = NS(num_cols=20, sub_terrains={"flat": NS(proportion=.45), "rough": NS(proportion=.55)})
    terrain = NS(cfg=NS(terrain_generator=generator), terrain_types=torch.tensor([0], dtype=torch.long))
    env = NS(scene=NS(terrain=terrain))
    cfg = NS(
        standing_fraction=0.0,
        rel_standing_envs=0.0,
        tracking_std=0.28,
        ranges=NS(lin_vel_x=(-0.8, 0.8), lin_vel_y=(-0.35, 0.35), ang_vel_z=(-0.8, 0.8)),
    )
    command = mdp.BalancedVelocityCommand(cfg, env)
    command.device = "cpu"
    command.vel_command_b = torch.zeros(1, 3)
    command.is_standing_env = torch.zeros(1, dtype=torch.bool)
    assert not command.standing_envs.any()
    command._resample_command(torch.tensor([0]))
    assert not command.is_standing_env.any()
    assert command.command_mode[0].item() != mdp.BalancedVelocityCommand.MODE_STANDING


def test_per_step_mode_metrics_do_not_mix_switched_commands(mdp):
    gen = NS(num_cols=20, sub_terrains={"flat": NS(proportion=0.45), "rough": NS(proportion=0.55)})
    terrain = NS(
        cfg=NS(terrain_generator=gen),
        terrain_levels=torch.zeros(2, dtype=torch.long),
        terrain_types=torch.tensor([0, 15], dtype=torch.long),
        update_env_origins=lambda *args: None,
    )
    cfg = NS(standing_fraction=0.0, rel_standing_envs=0.0, tracking_std=0.28)
    command = mdp.BalancedVelocityCommand(cfg, NS(scene=NS(terrain=terrain)))
    command.device = "cpu"
    command.vel_command_b = torch.zeros(2, 3)

    # First 5 steps: MODE_FORWARD with perfect tracking -> score == 1.0.
    command.command_mode[:] = mdp.BalancedVelocityCommand.MODE_FORWARD
    command.vel_command_b[:] = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    command.robot = NS(data=NS(
        root_lin_vel_b=torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        root_ang_vel_b=torch.zeros(2, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
    ))
    for _ in range(5):
        command._update_metrics()

    # Next 5 steps before reset: MODE_REVERSE with large error -> score < 0.2.
    command.command_mode[:] = mdp.BalancedVelocityCommand.MODE_REVERSE
    command.vel_command_b[:] = torch.tensor([[-0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])
    command.robot.data.root_lin_vel_b = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    for _ in range(5):
        command._update_metrics()

    class Scene(dict):
        pass

    scene = Scene(robot=NS(data=NS(root_pos_w=torch.zeros(2, 3))))
    scene.terrain, scene.env_origins = terrain, torch.zeros(2, 3)
    env = NS(
        num_envs=2, device="cpu", scene=scene, common_step_counter=10,
        reset_buf=torch.ones(2, dtype=torch.bool),
        episode_length_buf=torch.tensor([10, 10]), step_dt=0.02, max_episode_length=100,
        command_manager=NS(get_term=lambda name: command),
        termination_manager=NS(terminated=torch.zeros(2, dtype=torch.bool), active_terms=()),
        reward_manager=NS(
            get_term_cfg=lambda name: NS(weight=1.0),
            _episode_sums={n: torch.zeros(2) for n in ("track_lin_vel_x_exp", "track_lin_vel_y_exp", "track_ang_vel_z_exp")},
        ),
    )
    curriculum = mdp.TrackingTerrainCurriculum(None, env)
    metrics = curriculum(env, torch.arange(2))
    assert metrics["tracking/forward"].item() > 0.99
    assert metrics["tracking/reverse"].item() < 0.05
    assert "tracking/stop" in metrics


def test_eval_allterrain_presets_and_summary():
    path = Path(__file__).resolve().parents[1] / "training/scripts/eval_allterrain.py"
    spec = importlib.util.spec_from_file_location("eval_allterrain_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.COMMAND_PRESETS) == {"standing", "forward", "reverse", "lateral", "turning"}
    summary = mod.summarize_mode_metrics(
        terrain_names=["flat", "rough"],
        terrain_kind=[0, 0, 1, 1],
        vel_err_xy=[1.0, 2.0, 4.0, 6.0],
        vel_err_yaw=[0.5, 0.5, 1.0, 3.0],
        tracking_score=[9.0, 8.0, 5.0, 3.0],
        max_tilt_deg=[2.0, 4.0, 10.0, 20.0],
        action_rate_sum=[1.0, 3.0, 4.0, 8.0],
        step_counts=[10, 10, 10, 10],
        fell=[False, False, False, True],
        oob=[False, True, False, False],
    )
    assert summary["overall"]["envs"] == 4
    assert summary["overall"]["fall_rate"] == 0.25
    assert summary["overall"]["oob_rate"] == 0.25
    assert summary["terrain"]["flat"]["mean_vel_err_xy"] == 0.15
    assert summary["terrain"]["rough"]["max_tilt_deg"] == 20.0
