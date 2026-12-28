"""Single-variable CTS continuation checks without starting Isaac Sim."""
from types import SimpleNamespace as NS

import pytest

import as2w
from test_all_terrain import mdp

torch = pytest.importorskip("torch")


def test_stop_experiment_only_changes_task_and_duration():
    base = as2w.experiment_config("cts-vanilla")
    stop = as2w.experiment_config("cts-stop")
    assert stop == {**base, "task": "AS2W-AllTerrain-CTS-Stop-v0", "max_iterations": 500}


def test_stop_gate_reads_current_flat_command_after_resets(mdp):
    commands = torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
                             [.001, 0., 0.], [0., -.001, 0.], [0., 0., .001]])
    term = NS(standing_envs=torch.arange(6) == 0, flat_envs=torch.arange(6) != 2,
              vel_command_b=commands)
    robot = NS(root_lin_vel_b=torch.ones(6, 3), root_ang_vel_b=torch.ones(6, 3),
               joint_vel=torch.ones(6, 4))
    env = NS(scene={"robot": NS(data=robot)}, command_manager=NS(get_term=lambda name: term))
    wheels = NS(joint_ids=[0, 1, 2, 3])
    baseline = mdp.standing_motion_l2(env, wheels)
    assert baseline.tolist() == pytest.approx([3.79, 0, 0, 0, 0, 0])
    gated = mdp.standing_motion_l2(env, wheels, include_flat_stops=True)
    assert gated.tolist() == pytest.approx([3.79, 3.79, 0, 0, 0, 0])
    commands[1, 0] = .5
    commands[3] = 0
    after = mdp.standing_motion_l2(env, wheels, include_flat_stops=True)
    assert after.tolist() == pytest.approx([3.79, 0, 0, 3.79, 0, 0])


def test_forward_changes_only_uphill_columns(mdp):
    tiles = {"flat": .45, "rough": .35, "wide_stairs": .06, "wide_stairs_inv": .06,
             "narrow_stairs": .04, "narrow_stairs_inv": .04}
    gen = NS(num_cols=100, sub_terrains={k: NS(proportion=v) for k, v in tiles.items()})
    terrain = NS(cfg=NS(terrain_generator=gen), terrain_types=torch.arange(100))
    cfg = NS(standing_fraction=.15, rel_standing_envs=0.,
             ranges=NS(lin_vel_x=(-.8, .8), lin_vel_y=(-.35, .35), ang_vel_z=(-.8, .8)))
    env = NS(scene=NS(terrain=terrain))
    base = mdp.BalancedVelocityCommand(cfg, env)
    forward = mdp.StairForwardCommand(cfg, env)
    assert forward.uphill.nonzero().flatten().tolist() == [*range(86, 92), *range(96, 100)]
    for term in (base, forward):
        term.device = "cpu"
        term.vel_command_b = torch.zeros(100, 3)
        term.is_standing_env = torch.zeros(100, dtype=torch.bool)
        torch.manual_seed(42)
        term._resample_command(torch.arange(100))
        term._resample_command([87, 42, 97])
    mask = forward.uphill
    torch.testing.assert_close(forward.vel_command_b[~mask], base.vel_command_b[~mask])
    assert (forward.command_mode[mask] == forward.MODE_FORWARD).all()
    assert (forward.vel_command_b[mask, 1:] == 0).all()
    assert forward.vel_command_b[mask, 0].min() >= .2


def test_stair_exit_classification_survives_auto_reset():
    from training.scripts.eval_benchmark import Trial

    trial = object.__new__(Trial)
    trial.edge = 7.
    trial.oob_lateral = torch.zeros(5, dtype=torch.bool)
    trial.oob_back = torch.zeros_like(trial.oob_lateral)
    trial.oob_overshoot = torch.zeros_like(trial.oob_lateral)
    before_reset = torch.tensor([[6.6, 0.], [-6.6, 0.], [6.6, 1.1], [0., 0.], [0., 0.]])
    ended = torch.tensor([True, True, True, False, False])
    assert torch.equal(trial.classify_exit(before_reset[:, None], ended, tile_exit=True), ended)
    after_reset = torch.zeros(5, 5, 2)
    after_reset[3, 4, 1] = 1.05
    after_reset[4, 4, 0] = 4.5
    trial.classify_exit(after_reset, ~ended)
    assert trial.oob_lateral.tolist() == [False, False, True, True, False]
    assert trial.oob_back.tolist() == [False, True, False, False, False]
    assert trial.oob_overshoot.tolist() == [True, False, False, False, False]
