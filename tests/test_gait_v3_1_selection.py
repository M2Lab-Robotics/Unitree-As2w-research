"""Pre-registered V3.1 selection and missing-checkpoint cases."""

from copy import deepcopy

import pytest

pytest.importorskip("mujoco")
from simulation.eval_gait_v3 import cases
from simulation.manage_gait_v3_1 import dual, previous, rank


def grid():
    return [
        {
            "case": c,
            "xml": "same",
            "mujoco": "same",
            "fell": False,
            "lateral_exit": False,
            "success": True,
            "hit_s": 1.0,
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
            "policy_lr_asym": [0] * 5,
            "mirror_rms": 0.1,
            "leg_rms": 0.1,
            "peak_abs_yaw_deg": 4.0,
            "peak_abs_y_m": 0.1,
            "final_abs_yaw_deg": 3.0,
            "final_abs_y_m": 0.08,
            "pass2_abs_yaw_deg": 2.0,
            "pass2_abs_y_m": 0.06,
            "pitch_peak_0": 0.5,
            "pitch_peak_25": 0.4,
        }
        for c in cases(True)
    ]


def test_double_gate():
    v2 = grid()
    v3 = deepcopy(v2)
    new = deepcopy(v2)
    for r in new:
        r.update(drift=0.01, slip=0.003, peak_pitch_rate=0.7)
    assert not dual(v2, v3, new)["eligible"]
    for r in new:
        r.update(peak_abs_yaw_deg=3.0)
    assert dual(v2, v3, new)["eligible"]
    for r in v3:
        r.update(drift=0.009)
    assert not dual(v2, v3, new)["gates"]["drift"]
    for r in v3:
        r.update(success=False)
    assert not dual(v2, v3, new)["gates"]["alignment"]


def test_previous_and_ranking(tmp_path):
    for f in ("model_4000.pt", "model_5500.pt.partial", "model_6000.pt", "model_6500.pt"):
        (tmp_path / f).touch()
    assert previous(tmp_path, 6000) == 4000
    assert previous(tmp_path, 4000) is None
    r = {"groups": {"12cm_mu0.4": {"lateral_exit": [0, 1]}}, "passes": [14, 21], "drift": [0.1, 0.02]}
    assert rank(r, 6000) == [-21, 1, 0.02, 6000]


def test_supervisor_early_stop_missing_and_no_candidate(tmp_path, monkeypatch):
    import json
    from simulation import manage_gait_v3_1 as manager

    (tmp_path / "start_iteration").write_text("5001")
    (tmp_path / "training_finished").touch()
    for i in (5500, 6000, 6010):
        (tmp_path / f"model_{i}.pt").touch()
    base = grid()
    failed = deepcopy(base)
    for row in failed:
        row["success"] = False
    monkeypatch.setattr(manager, "evaluate", lambda p, folder: base if p == manager.BASE else failed)
    manager.monitor(tmp_path)
    assert "5500" in (tmp_path / "STOP").read_text()
    result = json.loads((tmp_path / "selection.json").read_text())
    assert result["candidate"] is None and not result["eligible"] and result["last"] == 6010


def test_supervisor_final_only(tmp_path, monkeypatch):
    import json
    from simulation import manage_gait_v3_1 as manager

    (tmp_path / "start_iteration").write_text("14001")
    (tmp_path / "training_finished").touch()
    (tmp_path / "model_14999.pt").touch()
    base = grid()
    candidate = deepcopy(base)
    for r in candidate:
        r.update(drift=0.01, slip=0.003, peak_pitch_rate=0.7, peak_abs_yaw_deg=3.0)

    def evaluate(path, folder, holdout=False):
        return base if path in (manager.BASE, manager.V3) else candidate

    monkeypatch.setattr(manager, "evaluate", evaluate)
    manager.monitor(tmp_path)
    result = json.loads((tmp_path / "selection.json").read_text())
    assert result["candidate"] == 14999 and result["eligible"] and result["steps"] == 1474560000
