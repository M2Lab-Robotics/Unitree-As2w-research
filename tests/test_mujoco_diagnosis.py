"""MuJoCo stance geometry and control-boundary diagnostics."""
import json

import numpy as np
import pytest

pytest.importorskip("mujoco")

from deploy.common.config import load_config
from simulation.runner import run_simulation


def test_stance_diagnostics(capsys):
    cfg = load_config()
    commands = []

    class Recorder:
        def step(self, q, dq, quat, omega, cmd):
            commands.append(cmd.copy())
            return np.asarray(cfg["default_dof_pos"]), np.zeros(16)

    run_simulation(cfg, Recorder(), scene=None, policy=None, command=[0.01, 0, 0], headless=True,
                   keyboard=False, seconds=2.16, stop_at=0.06, push_at=0.1, diagnostics=True,
                   noslip_iterations=5, initial_height=0.45, friction=0.4)
    result = json.loads(capsys.readouterr().out)["diagnostics"]
    assert result["initial_wheel_span_m"] == pytest.approx([0.440, 0.440])
    assert result["initial_foot_span_m"] == pytest.approx([0.3308, 0.3308])
    assert result["initial_base_z_m"] == pytest.approx(0.45)
    assert result["noslip_iterations"] == 5
    assert result["wheel_contact_mu"] == pytest.approx([0.4])
    assert result["push"]["whole"]["mean_abs_lateral_slip_m_s"] > 0
    assert result["push"]["whole"]["mean_speed_xy_m_s"] > 0
    assert len(result["push"]["whole"]["hip_mean_rad"]) == 4
    assert "front_wheel_box_contact" not in result
    assert result["initial"]["steady"] is None
    assert result["stop"]["whole"]["duration_s"] == pytest.approx(0.04)
    assert result["push"]["first_2s"]["duration_s"] == pytest.approx(2)
    assert result["push"]["steady"]["duration_s"] == pytest.approx(0.06)
    assert np.all(np.asarray(commands[:3])[:, 0] == 0.01)
    assert not np.any(commands[3:])

    run_simulation(cfg, None, scene=None, policy=None, command=[0, 0, 0], headless=True,
                   keyboard=False, seconds=0.02, diagnostics=True)
    other = json.loads(capsys.readouterr().out)["diagnostics"]
    assert other["initial_base_z_m"] == pytest.approx(0.6)
    assert other["noslip_iterations"] == 0
    assert "stop" not in other and "push" not in other
    assert other["initial"]["whole"]["mean_abs_lateral_slip_m_s"] is None


def test_box_contact_window():
    from simulation.runner import load_scene, StanceDiagnostics

    cfg = dict(load_config(), initial_base_position=[0.86, 0, 0.45])
    model, data = load_scene(cfg, "as2w_model/scene_terrain.xml")
    stance = StanceDiagnostics(model, data, model.body(cfg["base_link"]).id)
    for tick in range(1, 60):
        data.time = tick * 0.02
        stance.sample(data)
    report = stance.report()
    assert report["wheel_contact_mu"] == [1.0]
    assert report["front_wheel_box_contact"]["samples_first_1s"] == 50
