"""Straight-lane geometry and curriculum invariants without Isaac Sim."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def load_module(name):
    path = Path(__file__).resolve().parents[1] / "training/as2w_tasks" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = load_module("mdp/v2_rules.py")


def test_curriculum_streak_timeout_failure_cap_and_empty():
    level, streak = rules.next_level(
        torch.tensor([0, 0, 5, 6, 15, 2]), torch.tensor([0, 1, 1, 1, 1, 0]),
        torch.tensor([True, True, False, False, True, True]),
        torch.tensor([False, False, False, True, False, False]),
        torch.tensor([True]*5 + [False]), 15)
    assert level.tolist() == [0, 1, 5, 5, 15, 0]
    assert streak.tolist() == [1, 0, 0, 0, 0, 0]


def test_only_posture_cost_can_be_relaxed():
    q = torch.tensor([[.98, -.98]]).repeat(2, 1)
    limits = torch.tensor([-1., 1.]).expand(2, 2, 2)
    costs = rules.margin_cost(q, torch.zeros_like(q), limits, torch.tensor([False, True]))
    assert costs.tolist() == pytest.approx([2 * (.43**2 + .1**2), 2 * .1**2])


def test_mesh_tops_and_edges_match_all_curriculum_rows():
    pytest.importorskip("trimesh")
    mesh = load_module("terrains/step_v2.py")
    heights = mesh.STAGE_ONE_HEIGHTS
    assert len(heights) == 8 and all(a < b for a, b in zip(heights, heights[1:]))
    specs = (
        ("empty", 0, True, 1.5, .2),
        ("single_near", 1, False, .85, .2),
        ("single_far", 1, False, 1.2, .2),
        ("triple_near", 3, False, .85, .2),
        ("triple_far", 3, False, 1.2, .2),
    )
    tiles = {name: SimpleNamespace(count=count, empty=empty, edge=x, proportion=w, tread=.28,
                                   heights=heights, size=(8., 4.))
             for name, count, empty, x, w in specs}
    gen = SimpleNamespace(sub_terrains=tiles, num_cols=10, num_rows=len(heights), curriculum=True,
                          difficulty_range=(0., 1.), size=(8., 4.), seed=42)
    layout = rules.Layout(SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen),
                                          terrain_types=torch.arange(10)))
    assert layout.kind.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert layout.count.tolist() == [0, 0, 1, 1, 1, 1, 3, 3, 3, 3]
    assert max(layout.heights).item() == pytest.approx(.12)
    assert layout.signature["version"] == 2
    for row in range(len(heights)):
        count, height = layout.geometry(torch.full((10,), row))
        for col, tile in zip((0, 2, 4, 6, 8), tiles.values()):
            slabs, origin = mesh.lane_mesh((row + .5) / len(heights), tile)
            assert len(slabs) == count[col] + 1
            for k, slab in enumerate(slabs):
                assert slab.bounds[1, 2] == pytest.approx(k * height[col].item())
                if k:
                    assert slab.bounds[0, 0] - origin[0] == pytest.approx(tile.edge + (k-1)*tile.tread)


def test_cts_v2_window_rates_stay_live(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    from loco_rl import cts_metrics

    n = 4
    sig = {
        "version": 2, "heights": (0.04, 0.12),
        "tiles": (("empty", .2, True, 0, 1.5, .28),
                  ("single", .4, False, 1, .85, .28),
                  ("triple", .4, False, 3, .85, .28)),
    }
    keys = ("attempts", "passed", "lateral", "back", "overshoot", "fell",
            "active_lift", "contacts", "landing")

    class FakeCurriculum:
        v2_signature = sig
        sub_terrain_names = ["empty", "single", "triple"]
        terrain_kind = torch.tensor([0, 1, 2, 2])
        last_tracking = torch.zeros(n)
        has_episode = torch.ones(n, dtype=torch.bool)

        def __init__(self):
            self.totals = {k: torch.zeros(n) for k in keys}
            self.window_totals = {k: torch.zeros(n) for k in keys}
            self.by_row = torch.zeros(n, 2, 2)
            self.window_by_row = torch.zeros(n, 2, 2)

        def record(self, env_id, row, passed, fell):
            for store, rows in ((self.totals, self.by_row), (self.window_totals, self.window_by_row)):
                store["attempts"][env_id] += 1
                store["passed"][env_id] += int(passed)
                store["fell"][env_id] += int(fell)
                if env_id > 0:
                    rows[env_id, row, 0] += 1
                    rows[env_id, row, 1] += int(passed)

        def pop_window(self):
            t = {k: v.clone() for k, v in self.window_totals.items()}
            b = self.window_by_row.clone()
            for v in self.window_totals.values():
                v.zero_()
            self.window_by_row.zero_()
            return t, b

    cur = FakeCurriculum()
    # Early failures across both roles.
    for _ in range(9):
        cur.record(1, 0, passed=False, fell=True)
        cur.record(2, 1, passed=False, fell=True)
    cur.record(3, 1, passed=False, fell=True)

    net = SimpleNamespace(
        teacher_code=lambda c: torch.zeros(c.shape[0], c.shape[1], 32),
        student_encoder=lambda h: torch.zeros(h.shape[0], h.shape[1], 32),
        actor=lambda x: torch.zeros(x.shape[0], x.shape[1], 16),
    )
    buf = SimpleNamespace(
        observations=torch.zeros(2, n, 342), privileged_observations=torch.zeros(2, n, 255),
        dones=torch.zeros(2, n, 1), returns=torch.zeros(2, n, 1), values=torch.zeros(2, n, 1),
        teacher_mask=torch.tensor([True, True, True, False]),
    )
    alg = SimpleNamespace(
        storage=buf, actor_critic=net, role_stats=torch.zeros(2, 3),
        schedule="fixed", desired_kl=None, failures=torch.zeros(n),
    )
    cmd = SimpleNamespace(
        flat_envs=torch.tensor([True, False, False, False]),
        layout=SimpleNamespace(
            count=torch.tensor([0, 1, 3, 3]),
            geometry=lambda levels: (torch.tensor([0, 1, 3, 3]), torch.tensor([0., .04, .12, .12])),
        ),
    )
    sim = SimpleNamespace(
        scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=torch.tensor([0, 0, 1, 1]))),
        curriculum_manager=SimpleNamespace(cfg=SimpleNamespace(terrain_levels=SimpleNamespace(func=cur))),
        command_manager=SimpleNamespace(get_term=lambda _: cmd),
    )

    m1 = cts_metrics.diagnostics(alg, sim, False, 100)
    assert m1["Teacher/fall_rate"] == pytest.approx(1.0)
    assert m1["Teacher/step/1x4cm/pass_rate"] == pytest.approx(0.0)
    assert m1["Teacher/step/attempts"] == pytest.approx(18.0)

    # Next window has only clean passes; rates must reflect the new window, not early failures.
    cur.record(1, 0, passed=True, fell=False)
    cur.record(2, 1, passed=True, fell=False)
    cur.record(3, 1, passed=True, fell=False)
    m2 = cts_metrics.diagnostics(alg, sim, False, 200)
    assert m2["Teacher/fall_rate"] == pytest.approx(0.0)
    assert m2["Teacher/step/passed_per_attempt"] == pytest.approx(1.0)
    assert m2["Teacher/step/1x4cm/pass_rate"] == pytest.approx(1.0)
    assert m2["Teacher/step/3x12cm/pass_rate"] == pytest.approx(1.0)
    assert m2["Student/fall_rate"] == pytest.approx(0.0)
    assert m2["Student/step/3x12cm/pass_rate"] == pytest.approx(1.0)
    assert m2["Teacher/step/attempts"] == pytest.approx(20.0)
    assert m2["Student/step/attempts"] == pytest.approx(2.0)
