"""Synthetic control transitions. No Isaac Sim, training, or physical robot."""

import importlib.util
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
path = Path(__file__).resolve().parents[1] / "training/as2w_tasks/mdp/v2_events.py"
spec = importlib.util.spec_from_file_location("v2_events", path)
events = importlib.util.module_from_spec(spec)
spec.loader.exec_module(events)


def batch(n):
    base = torch.zeros(n, 3)
    base[:, 0] = .8
    base[:, 2] = .41
    quat = torch.tensor([1., 0., 0., 0.]).repeat(n, 1)
    feet = base[:, None].repeat(1, 4, 1)
    feet[:, :, 0] = .93
    feet[:, :, 1] = torch.tensor([-.1654, .1654, -.1654, .1654])
    feet[:, :, 2] = .086
    return events.StepEvents(n, "cpu"), dict(
        base_pos=base, base_quat=quat, hip_pos=base[:, None].repeat(1, 4, 1),
        foot_pos=feet, foot_quat=quat[:, None].repeat(1, 4, 1),
        force_z=torch.full((n, 4), 30.), calf_target=torch.full((n, 4), -1.4),
        calf_actual=torch.full((n, 4), -1.4), edge=torch.ones(n),
        height=torch.full((n,), .12), tread=torch.full((n,), .28),
        count=torch.ones(n, dtype=torch.long), failed=torch.zeros(n, dtype=torch.bool),
    )


def test_collision_offsets_rotate_with_feet():
    tracker, b = batch(1)
    centres = events.wheel_centres(b["foot_pos"], b["foot_quat"])
    assert (centres[0, 1, 1] - centres[0, 0, 1]).item() == pytest.approx(.440)
    b["foot_quat"][:] = torch.tensor([1., 1., 0., 0.]) / math.sqrt(2)
    tracker.update(**b)
    torch.testing.assert_close(tracker.centres, events.wheel_centres(b["foot_pos"], b["foot_quat"]))
    torch.testing.assert_close(tracker.centres[0, :, 2], .086 + torch.tensor([-.0546, .0546] * 2))


def test_true_lift_requires_command_then_response_with_load_transfer():
    tracker, b = batch(8)
    b["count"][4] = 0  # empty lane
    b["height"][5] = -.12  # downhill
    tracker.update(**b)
    b["calf_target"][:, 0] = -1.7
    b["calf_target"][2, 0] = -1.4  # passive compression
    b["force_z"][:, 0] = 0
    b["force_z"][1] = 0  # jump
    b["force_z"][3] = 30  # still loaded
    b["calf_actual"][6, 0] = -1.7  # target and joint move together
    tracker.update(**b)
    assert not tracker.unload_at.any()  # one noisy sample is insufficient
    b["calf_actual"][:, 0] = -1.65
    b["foot_pos"][:, 0, 2] += .06
    b["foot_pos"][:, 0, 0] += .01
    b["base_pos"][:, 0] += .01
    # Pure body pitch rotates the original hip-to-wheel vector, without shortening.
    angle = .4
    b["base_quat"][7] = torch.tensor([math.cos(angle / 2), 0., -math.sin(angle / 2), 0.])
    b["foot_pos"][7, 0, 0] = .8 + .13 * math.cos(angle) + .324 * math.sin(angle)
    b["foot_pos"][7, 0, 2] = .41 + .13 * math.sin(angle) - .324 * math.cos(angle)
    b["hip_pos"][7, 0, 0] -= .20
    b["foot_pos"][7, 0, 0] -= .20
    tracker.update(**b)
    assert tracker.active_lift.tolist() == [1., 0., 0., 0., 0., 0., 0., 0.]
    assert [t[0, 0, 0].item() for t in (tracker.contact_at, tracker.command_at,
                                        tracker.unload_at, tracker.lift_at)] == [1, 2, 3, 3]
    assert tracker.clearance[0].item() == pytest.approx(.06)
    assert not tracker.clearance[[1, 3, 4, 5]].any()
    b["foot_pos"][:, 0, 0] += .01
    b["base_pos"][:, 0] += .01
    tracker.update(**b)
    assert not tracker.active_lift.any()
    assert not tracker.clearance.any()


def test_correct_tread_only_once_and_no_credit_for_failed_or_reset_rows():
    tracker, b = batch(5)
    b["count"][:] = 3
    tracker.update(**b)
    b["foot_pos"][:, 0, 0] = 1.64
    b["foot_pos"][:, 0, 2] += .36
    b["force_z"][1, 0] = 0.
    b["failed"][2] = True
    b["foot_pos"][3, 2, 1] = 1.1
    tracker.reset(torch.tensor([4]))
    tracker.update(**b)
    assert tracker.landing.tolist() == [1., 0., 0., 0., 0.]
    assert tracker.landed[0, 0].tolist() == [False, False, True]
    assert tracker.outside.tolist() == [False, False, False, True, False]
    assert tracker.ticks.tolist() == [2, 2, 2, 2, 1]
    b["foot_pos"][0, 0, 0] = .90
    tracker.update(**b)
    b["foot_pos"][0, 0, 0] = 1.64
    tracker.update(**b)
    assert not tracker.landing.any()
    tracker.update(**b)
    assert tracker.longest_hold[0, 0, 2] == 2
    tracker.reset([0])
    assert not tracker.landed_at[0].any()
    assert not tracker.longest_hold[0].any()
    assert tracker.ticks[1] == 5


def test_stale_command_and_retreat_do_not_create_new_lift_credit():
    tracker, b = batch(1)
    tracker.update(**b)
    b["calf_target"][0, 0] = -1.7
    for _ in range(tracker.window + 1):
        tracker.update(**b)
    b["force_z"][0, 0] = 0.
    tracker.update(**b)
    b["calf_actual"][0, 0] = -1.6
    b["foot_pos"][0, 0, 2] += .06
    b["base_pos"][0, 0] += .01
    b["foot_pos"][0, 0, 0] += .01
    tracker.update(**b)
    assert tracker.active_lift.item() == 0
    assert tracker.clearance.item() == pytest.approx(.06)
    b["foot_pos"][0, 0, 2] += .01
    b["base_pos"][0, 0] -= .01
    tracker.update(**b)
    assert tracker.clearance.item() == 0
    b["base_pos"][0, 0] += .01
    b["foot_pos"][0, 0, 0] += .01
    tracker.update(**b)
    assert tracker.clearance.item() == 0


def test_pass_requires_four_wheels_three_loaded_and_unbroken_one_second_hold():
    tracker, b = batch(8)
    b["count"][1] = 0
    b["height"][7] = .02
    tracker.update(**b)
    b["base_pos"][:, 0] = 1.3
    b["foot_pos"][:, :, 0] = 1.24
    b["foot_pos"][:7, :, 2] += .12
    b["foot_pos"][1, :, 2] = .086
    b["foot_pos"][2, 3, 0] = .97  # rear wheel still behind
    b["force_z"][0, 0] = 0.
    b["force_z"][3, :2] = 0.
    b["base_pos"][4, 1] = 1.01
    tracker.reset([5])  # spawn after finish
    b["base_vel"] = torch.zeros(8, 3)
    for _ in range(49):
        tracker.update(**b)
    assert not tracker.passed.any()
    b["base_vel"][6, 0] = .3
    tracker.update(**b)
    assert tracker.passed.tolist() == [True, True, False, False, False, False, False, False]
    assert tracker.stable[6] == 0
    assert not tracker.landed[1].any()
    tracker.reset()
    assert not tracker.passed.any() and not tracker.over.any()


def test_early_command_and_post_edge_fold_still_register_active_lift():
    tracker, b = batch(1)
    # Place wheel FR at dx = -0.22 m (inside widened 0.25 m approach, outside 0.20 m near).
    b["base_pos"][:, 0] = .65
    b["foot_pos"][:, :, 0] = .78
    b["hip_pos"][:, :, 0] = .65
    tracker.update(**b)
    # Issue fold command at dx = -0.22 m and begin unloading.
    b["calf_target"][:, 0] = -1.7
    b["force_z"][:, 0] = 0.
    tracker.update(**b)
    assert tracker.command_at[0, 0, 0].item() == 2
    assert tracker.active_lift.item() == 0
    # Complete unloading and 0.04+ m fold just past the edge (dx = +0.04 m), before landing.
    b["base_pos"][:, 0] = .91
    b["foot_pos"][:, :, 0] = 1.04
    b["hip_pos"][:, :, 0] = .91
    b["calf_actual"][:, 0] = -1.65
    b["foot_pos"][:, 0, 2] += .06
    tracker.update(**b)
    assert tracker.active_lift.item() == 1.
    assert tracker.unload_at[0, 0, 0].item() == 3
    assert tracker.lift_at[0, 0, 0].item() == 3
    # No clearance credit past dx = +0.02 m (near stays gated to pre-crossing).
    assert tracker.clearance.item() == 0.


def test_narrow_tread_gates_later_edge_until_prior_crossed():
    tracker, b = batch(1)
    b["count"][:] = 3
    b["tread"][:] = .15
    # Start before edge 0 so _approached is armed for all edges.
    b["base_pos"][:, 0] = .80
    b["foot_pos"][:, :, 0] = .90
    tracker.update(**b)
    # Move to dx0 = +0.01 (edge 0 not crossed yet) and dx1 = -0.14 (inside edge 1's near zone).
    b["base_pos"][:, 0] = .88
    b["foot_pos"][:, :, 0] = 1.01
    tracker.update(**b)
    assert tracker.contact_at[0, 0, 0].item() == 2
    assert tracker.contact_at[0, 0, 1].item() == 0
    # Cross edge 0 (dx0 = +0.03); edge 1 (at 1.15, dx1 = -0.12) is not yet eligible until next tick.
    b["foot_pos"][:, :, 0] = 1.03
    tracker.update(**b)
    assert tracker.over[0, 0, 0].item() is True
    assert tracker.contact_at[0, 0, 1].item() == 0
    # Next tick (dx1 = -0.07, inside contact_at window dx >= -0.086) arms edge 1.
    b["foot_pos"][:, :, 0] = 1.08
    tracker.update(**b)
    assert tracker.contact_at[0, 0, 1].item() == 4
