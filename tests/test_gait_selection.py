from copy import deepcopy

import pytest

pytest.importorskip("mujoco")
from simulation.eval_gait_v3 import cases
from simulation.gait_selection import compare


def test_holdout_and_paired_rejection():
    assert len(list(cases(False))) == 51
    grid = [
        {
            "case": c,
            "xml": "a",
            "mujoco": "3",
            "fell": False,
            "lateral_exit": False,
            "success": True,
            "hit_s": 1.0,
            "min_vx": 0.3,
            "peak_pitch_rate": 1.0,
            "speed": 0.01,
            "yaw": 0.01,
            "drift": 0.1,
            "slip": 0.01,
            "shear_p95": 0.3,
            "span_ptp": [0.1, 0.1],
            "axis_speed": 0.4,
            "error": 0.1,
            "brake_m": 0.05,
        }
        for c in cases(True)
    ]
    assert len(grid) == 165
    assert not compare(grid, grid, True)["eligible"]
    other = deepcopy(grid)
    for r in other:
        r.update(drift=0.04, slip=0.004, peak_pitch_rate=0.7)
    assert compare(grid, other, True)["eligible"]
    other[0]["fell"] = True
    assert compare(grid, other, True)["severe"]
    with pytest.raises(ValueError, match="differ"):
        compare(grid, other[::-1])


def test_fallen_flat_none_metrics_json_safe():
    import json

    grid = [
        {
            "case": c,
            "xml": "a",
            "mujoco": "3",
            "fell": False,
            "lateral_exit": False,
            "success": True,
            "hit_s": 1.0,
            "min_vx": 0.3,
            "peak_pitch_rate": 1.0,
            "speed": 0.01,
            "yaw": 0.01,
            "drift": 0.1,
            "slip": 0.01,
            "shear_p95": 0.3,
            "span_ptp": [0.1, 0.1],
            "axis_speed": 0.4,
            "error": 0.1,
            "brake_m": 0.05,
        }
        for c in cases(False)
    ]
    cand = deepcopy(grid)
    for row in cand:
        if not row["case"][3] and row["case"][0] == "stand":
            row["fell"] = True
            row["slip"] = None
            row["shear_p95"] = None
    result = compare(grid, cand, False)
    assert result["severe"] is True
    assert result["eligible"] is False
    assert result["gates"]["slip"] is False
    assert result["gates"]["shear_p95"] is False
    json.dumps(result, allow_nan=False)


def test_early_stop_and_single_holdout(monkeypatch, tmp_path):
    from simulation import manage_gait_v3 as m

    (tmp_path / "start_iteration").write_text("15000")
    (tmp_path / "training_finished").touch()
    for it in [16000, 17000, 17002]:
        (tmp_path / f"model_{it}.pt").touch()
    calls = []

    def evaluate(ckpt, folder, holdout=False):
        calls.append((ckpt.stem, holdout))
        return ckpt.stem

    def compare(base, name, holdout=False):
        return {"rank": [int(name.split("_")[1])], "severe": False, "benefit": False, "eligible": False}

    monkeypatch.setattr(m, "evaluate", evaluate)
    monkeypatch.setattr(m, "compare", compare)
    m.monitor(tmp_path, [])
    assert (tmp_path / "STOP").exists()
    assert [k for k, h in calls if h] == ["model_14999", "model_16000"]
