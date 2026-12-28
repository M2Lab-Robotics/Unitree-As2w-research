"""Offline deployment command checks. Never start a controller or SDK."""
import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deploy import cli


@pytest.fixture(autouse=True)
def no_launch(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected process launch")

    monkeypatch.setattr(cli.os, "execv", unexpected)
    monkeypatch.setattr(cli.subprocess, "Popen", unexpected)
    monkeypatch.setattr(cli.subprocess, "run", unexpected)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    path = tmp_path / "test bundle"
    path.mkdir()
    for suffix in ("onnx", "json", "yaml"):
        (path / f"policy.{suffix}").touch()
    # Keep real local hardware settings out of the tests.
    configs = tmp_path / "deploy/configs"
    configs.mkdir(parents=True)
    sim = "deploy/configs/hardware.sim.yaml"
    (tmp_path / sim).write_bytes((cli.ROOT / sim).read_bytes())
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    return str(path)


def preview(capsys, *args):
    assert cli.main([*args, "--dry-run"]) == 0
    return [shlex.split(line) for line in capsys.readouterr().out.splitlines()]


def test_build_auto_detection(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "DEPS", tmp_path)
    for file in ("onnxruntime-test/include/onnxruntime_cxx_api.h",
                 "cpp_downloads/yaml-cpp/CMakeLists.txt", "cpp_downloads/json/CMakeLists.txt"):
        path = tmp_path / file
        path.parent.mkdir(parents=True)
        path.touch()
    configure, build = preview(capsys, "build", "--jobs", "2")
    assert f"-DUNITREE_SDK2_ROOT={tmp_path}/unitree_sdk2" in configure
    assert f"-DONNXRUNTIME_ROOT={tmp_path}/onnxruntime-test" in configure
    assert f"-DFETCHCONTENT_SOURCE_DIR_YAML_CPP={tmp_path}/cpp_downloads/yaml-cpp" in configure
    assert f"-DFETCHCONTENT_SOURCE_DIR_JSON={tmp_path}/cpp_downloads/json" in configure
    assert build[-2:] == ["--parallel", "2"]


def test_offline_check(bundle, capsys):
    assert cli.main(["--dry-run", "check", bundle]) == 0
    cmd = shlex.split(capsys.readouterr().out)
    assert cmd[1].endswith("deploy/check.py")
    assert cmd[2:] == [bundle + "/policy.onnx", "--config", bundle + "/policy.yaml"]


def test_local_simulation(bundle, capsys):
    bridge, control = preview(capsys, "sim-dds", bundle)
    assert bridge[0].endswith("as2w_sim_bridge") and "--auto-sequence" in bridge
    assert control[0].endswith("as2w_control") and "--sim-bridge" in control
    for cmd in (bridge, control):
        assert cmd[cmd.index("--interface") + 1] == "lo"
        assert cmd[cmd.index("--domain-id") + 1] == "17"
        assert "--takeover" not in cmd


@pytest.mark.parametrize("action", ["shadow", "switch", "run"])
def test_physical_preview(bundle, capsys, tmp_path, action):
    extra = ["--stage", "air"] if action == "run" else []
    cmd, = preview(capsys, action, bundle, *extra)
    assert cmd[cmd.index("--interface") + 1] == "enp131s0"
    assert "--sim-bridge" not in cmd
    if action == "run":
        assert {"--execute", "--takeover", "--hold-current"} <= set(cmd)
        assert cmd[cmd.index("--control-mode") + 1] == "pd"
        assert cmd[cmd.index("--command-source") + 1] == "zero"
        assert "--auto-enter" not in cmd
        assert cmd[cmd.index("--trace") + 1].endswith(".jsonl")
    else:
        assert {"--execute", "--takeover"}.isdisjoint(cmd)
        assert cmd[0].endswith("as2w_shadow") if action == "shadow" else cmd[1].endswith("remote_switcher.py")
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("stage", ["hold", "air", "ground"])
def test_stage_time_limits(bundle, capsys, stage):
    cmd, = preview(capsys, "run", bundle, "--stage", stage)
    if stage == "hold":
        assert cmd[cmd.index("--seconds") + 1] == "1.5"
        assert "--policy-seconds" not in cmd
    else:
        assert cmd[cmd.index("--seconds") + 1] == "15"
        assert cmd[cmd.index("--policy-seconds") + 1] == "5"


@pytest.mark.parametrize("action, options", [
    ("sim-dds", "--interface eth0"),
    ("sim-dds", "--domain-id 0"),
    ("shadow", "--interface lo"),
    ("switch", "--interface lo"),
    ("run", ""),
    ("run", "--stage hold --seconds 5"),
    ("run", "--stage hold --policy-seconds 1"),
    ("run", "--stage air --seconds nan"),
    ("run", "--stage ground --policy-seconds 0"),
    ("run", "--stage hold --interface lo"),
])
def test_reject_invalid_preview(bundle, action, options):
    with pytest.raises(SystemExit, match="2"):
        cli.main([action, bundle, *options.split(), "--dry-run"])


def test_reject_missing_or_sim_hardware(bundle, capsys):
    with pytest.raises(SystemExit, match="2"):
        cli.main(["run", bundle, "--stage", "air"])
    assert "hardware.example.yaml" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        cli.main(["switch", bundle, "--hardware", str(cli.ROOT / "deploy/configs/hardware.sim.yaml"), "--dry-run"])


def test_cleanup_if_controller_fails_to_start(bundle, monkeypatch):
    bridge = Mock()
    bridge.poll.return_value = None
    monkeypatch.setattr(cli.subprocess, "Popen", Mock(side_effect=[bridge, OSError("missing controller")]))
    monkeypatch.setattr(cli.time, "sleep", Mock())
    monkeypatch.setattr(cli, "load_config", Mock())
    monkeypatch.setattr(cli, "PolicyRuntime", Mock())
    with pytest.raises(SystemExit, match="2"):
        cli.main(["sim-dds", bundle])
    bridge.terminate.assert_called_once()
    bridge.communicate.assert_called_once()


@pytest.mark.parametrize("crc_errors, domain", [(0, 17), (1, 17), (0, 18)])
def test_simulation_summary(bundle, monkeypatch, crc_errors, domain):
    bridge, controller = Mock(returncode=0), Mock(returncode=0)
    bridge.poll.side_effect = [None, 0]
    bridge.communicate.return_value = (
        '[BRIDGE_SUMMARY] {"reason":"completed","interface":"lo","domain_id":17,'
        '"finite_state":true,"rx_cmds":1,"crc_errors":%d}' % crc_errors, None)
    controller.communicate.return_value = (
        '[SUMMARY] {"reason":"completed","inferred_steps":1,"policy_enabled":true,'
        '"history_frames":6,"input_size":342,"interface":"lo","domain_id":%d}' % domain, None)
    monkeypatch.setattr(cli.subprocess, "Popen", Mock(side_effect=[bridge, controller]))
    monkeypatch.setattr(cli.time, "sleep", Mock())
    monkeypatch.setattr(cli, "load_config", Mock())
    monkeypatch.setattr(cli, "PolicyRuntime", Mock(return_value=SimpleNamespace(history_frames=6, input_size=342)))
    if crc_errors or domain != 17:
        with pytest.raises(SystemExit, match="2"):
            cli.main(["sim-dds", bundle])
    else:
        assert cli.main(["sim-dds", bundle]) == 0
