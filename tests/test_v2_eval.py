"""Synthetic first-episode tests. No simulator or checkpoint required."""

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from training.scripts.eval_step_v2 import EVENTS, parse_args, rollout, summarize


def test_fixed_lane_cli():
    opts = parse_args(["model.pt", "--paired", "--count", "3"])
    assert opts.seeds == [42, 100, 2026] and opts.num_envs == 50
    assert (opts.count, opts.height, opts.tread, opts.speed) == (3, .12, .28, .5)
    assert parse_args(["model.pt", "--count", "0"]).height == 0.
    for flags in (["--speed", "nan"], ["--seeds", "42", "42"], ["--teacher", "--paired"]):
        with pytest.raises(SystemExit):
            parse_args(["model.pt", *flags])


class Env:
    num_envs = 6
    device = "cpu"
    max_episode_length = 4
    step_dt = .02

    def __init__(self):
        self.unwrapped = self
        self.robot = NS(root_lin_vel_b=torch.zeros(6, 3), root_ang_vel_b=torch.zeros(6, 3))
        self.scene = {"robot": NS(data=self.robot)}
        self.commands = torch.ones(6, 3)
        self.command_manager = NS(get_command=lambda _: self.commands)
        self.lane = NS(last={key: torch.zeros(6) for key in EVENTS}, finished=torch.zeros(6, dtype=torch.bool))
        self.termination_manager = NS(get_term_cfg=lambda _: NS(func=self.lane))

    def observations(self):
        return torch.full((6, 342), self.tick), {"observations": {"critic": torch.full((6, 255), self.tick)}}

    def reset(self):
        self.tick = 0
        return self.observations()

    def step(self, actions):
        self.tick += 1
        assert actions.shape == (6, 16)
        # Row 0 ends early and keeps resetting. Row 5 crosses but fails the hold.
        done = torch.tensor([True] + [self.tick == 4] * 5)
        last = self.lane.last
        last["height"].fill_(.12)
        last["count"].fill_(3)
        last["lateral"][0] = self.tick == 1
        last["active_lift"][0] = self.tick
        last["back"][1] = last["overshoot"][2] = last["fell"][3] = last["passed"][4] = 1
        last["contacts"][4] = 10
        last["landing"][4] = 12
        self.robot.root_lin_vel_b[:, 0] = self.tick
        self.robot.root_ang_vel_b[:, 1] = -1
        if self.tick == 2:
            self.commands[:, 0] = 0
            self.lane.finished[4:] = True
        if self.tick >= 3:
            self.robot.root_lin_vel_b[:, 0] = 999
            self.robot.root_ang_vel_b[:, 1] = 999
        self.robot.root_ang_vel_b[done, 1] = 999
        obs, extras = self.observations()
        return obs, None, done, extras


@pytest.mark.parametrize("role", ["student", "teacher"])
def test_same_frame_and_first_episode_only(role):
    env = Env()

    def policy(inputs):
        if role == "teacher":
            history, critic, mask = inputs
            assert mask.all() and (critic == env.tick).all()
        else:
            history = inputs
        assert history.shape == (6, 342) and (history == env.tick).all()
        return torch.zeros(6, 16)

    row = rollout(env, policy, role, 42)
    summary = summarize([row, row], 3, .12)
    assert summary["attempts"] == 12
    assert summary["crossed"] == 4 and summary["success"] == 2
    assert summary["timeout"] == summary["falls"] == 2
    assert summary["active_lift"] == 2 and summary["contacts"] == 20 and summary["landing"] == 24
    assert summary["out_of_bounds"] == 6
    assert all(summary[k] == 2 for k in ("oob_lateral", "oob_back", "oob_overshoot"))
    assert summary["mean_vx_std_m_s"] == .5
    assert summary["p95_abs_pitch_rate_rad_s"] == 1 and summary["pitch_samples"] == 20
    with pytest.raises(ValueError, match="geometry"):
        summarize([row], 3, .10)
