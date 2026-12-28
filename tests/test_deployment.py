"""Contract, mapping and offline pipeline tests; no robot communication."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import pytest

from deploy.common.bundle import resolve_policy_bundle, validate_dds_target
from deploy.common.config import DEFAULT_CONFIG, HISTORY_FRAMES, ROOT, load_config, config_digest, validate_hardware
from deploy.common.runtime import PolicyRuntime, gravity_in_body, pd_torque


@pytest.fixture
def policy(tmp_path, request):
    cfg = load_config()
    history_frames = getattr(request, "param", 1)
    input_size = cfg["num_observations"] * history_frames
    # Distinct weights ensure that reversing the history changes every action.
    weight = np.zeros((input_size, 16), np.float32)
    if history_frames > 1:
        weight[6::57] = np.arange(1, history_frames + 1, dtype=np.float32)[:, None] / 64
    bias = np.arange(16, dtype=np.float32)/32
    graph = helper.make_graph([
        helper.make_node("MatMul", ["observation", "weight"], ["linear"]),
        helper.make_node("Add", ["linear", "bias"], ["action"]),
    ], "synthetic-test-only", [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1,input_size])],
       [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1,16])],
       initializer=[numpy_helper.from_array(weight, "weight"),
                    numpy_helper.from_array(bias,"bias")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("",17)])
    model.ir_version = 9
    path = tmp_path/"synthetic.onnx"
    onnx.save(model, path)
    metadata = {"config_sha256": config_digest(cfg), "policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if history_frames > 1:
        metadata.update(inputs=input_size, history_frames=history_frames, history_order="newest_to_oldest",
                        history_initialization="repeat_first_frame")
    path.with_suffix(".json").write_text(json.dumps(metadata))
    path.with_name("policy.yaml").write_bytes(DEFAULT_CONFIG.read_bytes())
    return path


def test_gravity_matches_mujoco_rotation():
    rng = np.random.default_rng(4)
    for _ in range(20):
        q = rng.normal(size=4);q /= np.linalg.norm(q)
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix,q)
        np.testing.assert_allclose(gravity_in_body(q),matrix.reshape(3,3).T@[0,0,-1],atol=1e-6)


@pytest.mark.parametrize("policy", [HISTORY_FRAMES], indirect=True)
def test_history_policy_pads_first_frame_and_resets(policy):
    cfg = load_config()
    runtime = PolicyRuntime(policy, cfg)
    assert runtime.input_size == 342 and runtime.history_frames == 6
    state = (cfg["default_dof_pos"], np.zeros(16), [1, 0, 0, 0], np.zeros(3))
    runtime.step(*state, [1, 0, 0])
    np.testing.assert_array_equal(runtime.history[:, 6], [1] * HISTORY_FRAMES)
    runtime.step(*state, [2, 0, 0])
    runtime.step(*state, [3, 0, 0])
    np.testing.assert_array_equal(runtime.history[:, 6], [3, 2] + [1] * (HISTORY_FRAMES - 2))
    runtime.reset()
    runtime.step(*state, [4, 0, 0])
    np.testing.assert_array_equal(runtime.history[:, 6], [4] * HISTORY_FRAMES)
    np.testing.assert_array_equal(runtime.history[:, -16:], 0)


@pytest.mark.parametrize("policy", [HISTORY_FRAMES], indirect=True)
def test_history_weighted_inference_and_policy_entry(policy):
    from deploy.python.sim_to_real import enter_policy

    cfg = load_config()
    runtime = PolicyRuntime(policy, cfg)
    state = (cfg["default_dof_pos"], np.zeros(16), [1, 0, 0, 0], np.zeros(3))
    window = []
    previous = np.zeros(16)
    for step in range(1, 11):
        speed = step / 16
        runtime.step(*state, [speed, 0, 0])
        window = ([speed] + window[:5]) if window else [speed] * 6
        expected = np.arange(16) / 32 + np.dot(window, np.arange(1, 7)) / 64
        np.testing.assert_array_equal(runtime.history[:, 6], window)
        np.testing.assert_array_equal(runtime.history[0, -16:], previous)
        np.testing.assert_allclose(runtime.previous_action, expected, atol=1e-6)
        previous = expected

    for ready, enabled, pressed in [(False, False, True), (True, True, True), (True, False, False)]:
        assert not enter_policy(runtime, ready=ready, enabled=enabled, pressed=pressed)
        np.testing.assert_array_equal(runtime.previous_action, previous)
    assert enter_policy(runtime, ready=True, enabled=False, pressed=True)
    assert runtime.history is None
    np.testing.assert_array_equal(runtime.previous_action, 0)
    np.testing.assert_array_equal(runtime.filtered_action, 0)
    runtime.step(*state, [-0.25, 0, 0])
    np.testing.assert_array_equal(runtime.history[:, 6], -0.25)
    np.testing.assert_array_equal(runtime.history[:, -16:], 0)


@pytest.mark.parametrize("policy", [HISTORY_FRAMES], indirect=True)
@pytest.mark.parametrize("field,value", [
    ("history_frames", None), ("history_frames", 6.0), ("history_frames", 2),
    ("history_order", None), ("history_order", "oldest_to_newest"),
    ("history_initialization", None), ("history_initialization", "zero"),
    ("inputs", None), ("inputs", 57), ("inputs", 342.0),
    ("outputs", 16.0), ("outputs", 15),
])
def test_reject_invalid_history_contract(policy, field, value):
    path = policy.with_suffix(".json")
    meta = json.loads(path.read_text())
    if value is None:
        del meta[field]
    else:
        meta[field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        PolicyRuntime(policy, load_config())


@pytest.mark.parametrize("fields", [
    {"history_frames": 1}, {"history_frames": True, "inputs": 57},
    {"history_order": "newest_to_oldest"}, {"history_initialization": "repeat_first_frame"},
    {"history_frames": 6, "inputs": 342, "history_order": "newest_to_oldest",
     "history_initialization": "repeat_first_frame"},
])
def test_reject_invalid_single_frame_contract(policy, fields):
    path = policy.with_suffix(".json")
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))
    with pytest.raises(ValueError):
        PolicyRuntime(policy, load_config())


@pytest.mark.parametrize("side", ["input", "output"])
def test_policy_requires_float32_io(policy, side):
    model = onnx.load(policy)
    graph = model.graph
    if side == "input":
        graph.input[0].type.tensor_type.elem_type = TensorProto.DOUBLE
        graph.node[0].input[0] = "converted"
        graph.node.insert(0, helper.make_node("Cast", ["observation"], ["converted"], to=TensorProto.FLOAT))
    else:
        graph.output[0].type.tensor_type.elem_type = TensorProto.DOUBLE
        graph.node[-1].output[0] = "converted"
        graph.node.append(helper.make_node("Cast", ["converted"], ["action"], to=TensorProto.DOUBLE))
    onnx.save(model, policy)
    path = policy.with_suffix(".json")
    meta = json.loads(path.read_text())
    meta["policy_sha256"] = hashlib.sha256(policy.read_bytes()).hexdigest()
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="float32"):
        PolicyRuntime(policy, load_config())


@pytest.mark.parametrize("switcher", [False, True])
def test_bad_bundle_rejected_before_sdk_import(policy, switcher, monkeypatch):
    from deploy import remote_switcher
    from deploy.python import sim_to_real

    policy.write_bytes(b"corrupt")
    cmd = ["test", "--policy", str(policy), "--hardware", str(ROOT / "deploy/configs/hardware.sim.yaml"),
           "--sim-bridge", "--interface", "lo"]
    if switcher:
        cmd.extend(["--control-bin", sys.executable])
    monkeypatch.setattr(sys, "argv", cmd)
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.core.channel", None)
    with pytest.raises(ValueError, match="checksum differs"):
        (remote_switcher if switcher else sim_to_real).main()


def test_bundle_resolution_requires_all_files(policy):
    bundle = policy.parent
    config = bundle / "policy.yaml"
    assert resolve_policy_bundle(policy) == (policy, config)
    policy.with_suffix(".json").rename(bundle / "policy.json")
    policy = policy.rename(bundle / "policy.onnx")
    assert resolve_policy_bundle(bundle) == (policy, config)
    config.rename(bundle / "custom.yaml")
    with pytest.raises(FileNotFoundError, match="policy.yaml"):
        resolve_policy_bundle(policy)
    assert resolve_policy_bundle(bundle, DEFAULT_CONFIG) == (policy, DEFAULT_CONFIG)
    policy.with_suffix(".json").rename(bundle / "other.json")
    with pytest.raises(FileNotFoundError, match="policy.json"):
        resolve_policy_bundle(policy, DEFAULT_CONFIG)


def test_dds_target_rejects_ambiguous_flags_and_domains():
    validate_dds_target("lo", {"sim_only": True}, sim_bridge=True, domain_id=1)
    validate_dds_target("eth0", {}, sim_bridge=False, domain_id=0)
    for interface, sim_only, bridge, domain in [
        ("lo", "true", True, 1), ("eth0", "false", False, 0), ("", False, False, 0),
        ("lo", False, False, 0), ("eth0", False, False, 1), ("lo", True, True, -1),
        ("lo", True, True, True),
    ]:
        with pytest.raises(ValueError):
            validate_dds_target(interface, {"sim_only": sim_only}, sim_bridge=bridge, domain_id=domain)


def test_policy_observation_filter_and_wheel_control(policy):
    cfg = load_config(); runtime = PolicyRuntime(policy,cfg)
    q = np.asarray(cfg["default_dof_pos"])+0.1
    obs = runtime.observation(q,np.ones(16),[1,0,0,0],[1,2,3],[0.2,0.3,0.4])[0]
    np.testing.assert_allclose(obs[:9],[0.25,0.5,0.75,0,0,-1,0.2,0.3,0.4],atol=1e-6)
    np.testing.assert_allclose(obs[9:21],0.1,atol=1e-6)
    np.testing.assert_array_equal(obs[21:25],0)
    np.testing.assert_allclose(obs[25:41],0.05)
    q_des,dq_des = runtime.step(q,np.zeros(16),[1,0,0,0],[0,0,0],[0,0,0])
    alpha = 1-np.exp(-2*np.pi*np.asarray(cfg["filter_cutoff_hz"])*cfg["control_dt"])
    filtered = alpha*np.arange(16)/32
    np.testing.assert_allclose(q_des[:12],np.asarray(cfg["default_dof_pos"])[:12]+filtered[:12]*np.asarray(cfg["action_scale"])[:12])
    np.testing.assert_allclose(dq_des[12:],filtered[12:]*5)
    np.testing.assert_allclose(runtime.previous_action,np.arange(16)/32)
    np.testing.assert_array_equal(np.asarray(cfg["rl_kp"])[12:],0)
    runtime.reset();np.testing.assert_array_equal(runtime.previous_action,0)


def test_mjcf_mapping_and_torque_limits():
    cfg=load_config();m=mujoco.MjModel.from_xml_path(str(ROOT/cfg["scene"]))
    assert len({m.joint(n).id for n in cfg["joint_names"]})==16
    assert [m.joint(n).qposadr[0] for n in cfg["joint_names"]] != list(range(7,23))
    torque=pd_torque(cfg,np.zeros(16),np.zeros(16),np.full(16,1000),np.full(16,1000))
    assert np.all(np.abs(torque)<=cfg["torque_limits"])


def test_bad_hardware_is_rejected_before_sdk_import():
    with pytest.raises(ValueError,match="not been verified"):
        validate_hardware({"verified":False})
    result=subprocess.run([sys.executable,"deploy/python/sim_to_real.py","--policy","missing.onnx",
                           "--interface","dummy-test-interface","--execute"],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode != 0
    assert "hardware parameters have not been verified" in result.stderr
    assert "unitree_sdk2py" not in result.stderr


def test_observation_clips_before_scaling(policy):
    runtime=PolicyRuntime(policy,load_config())
    obs=runtime.observation(np.zeros(16),np.full(16,10000),[1,0,0,0],[10000,0,0],[0,0,0])[0]
    assert obs[0]==25 and obs[25]==5


def test_metadata_rejects_mismatch(policy):
    cfg=load_config();cfg["action_scale"][0]=0.999
    with pytest.raises(ValueError,match="configuration differ"):
        PolicyRuntime(policy,cfg)


def test_sim_to_sim_pipeline_with_synthetic_policy(policy):
    result=subprocess.run([sys.executable,"simulation/sim_to_sim.py","--policy",str(policy),
                           "--headless","--seconds","2"],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    report=json.loads(result.stdout)
    assert report["steps"]==1000 and report["finite_state"] and report["max_contacts"]>0


def test_scene_without_keyframes_and_passive_mode():
    from simulation.sim_to_sim import load_scene
    cfg=load_config()
    model,data=load_scene(cfg)
    assert model.nkey == 0
    assert data.qpos[2] == 0.6
    np.testing.assert_allclose([data.qpos[model.joint(n).qposadr[0]] for n in cfg["joint_names"]],
                               cfg["default_dof_pos"])
    result=subprocess.run([sys.executable,"simulation/sim_to_sim.py","--passive",
                           "--headless","--seconds","0.2"],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)["passive"] is True


def test_terrain_override_preserves_contract():
    from simulation.sim_to_sim import load_scene
    cfg=load_config()
    before=config_digest(cfg)
    model,data=load_scene(cfg,ROOT/"as2w_model/scene_terrain.xml")
    assert model.ngeom>100 and config_digest(cfg)==before
    assert np.isfinite(data.xpos).all()


def test_remote_velocity_is_bounded_and_has_deadband():
    from types import SimpleNamespace
    from deploy.common.runtime import remote_velocity_command
    command=remote_velocity_command(SimpleNamespace(ly=2.0,lx=-0.05,rx=-1.0))
    np.testing.assert_allclose(command,[1.0,0.0,np.pi/4])
    with pytest.raises(ValueError,match="remote controller"):
        remote_velocity_command(SimpleNamespace(ly=float("nan"),lx=0,rx=0))


def test_sim_to_sim_base_angular_velocity_uses_body_frame():
    import mujoco
    from simulation.sim_to_sim import base_angular_velocity, load_scene
    cfg=load_config()
    model,data=load_scene(cfg)
    base=model.body(cfg["base_link"]).id
    data.qvel[5]=1.0  # pure yaw rate around base_link +Z
    mujoco.mj_forward(model,data)
    np.testing.assert_allclose(base_angular_velocity(model,data,base),[0.0,0.0,1.0],atol=1e-6)


def test_keyboard_teleop_updates_clamps_and_resets():
    from simulation.sim_to_sim import KeyboardTeleop
    teleop=KeyboardTeleop()
    for _ in range(10):
        teleop.on_key(KeyboardTeleop.KEY_UP)
    teleop.on_key(KeyboardTeleop.KEY_Z)
    teleop.on_key(KeyboardTeleop.KEY_LEFT)
    teleop.on_key(KeyboardTeleop.KEY_9)
    cmd,reset,push,follow=teleop.snapshot()
    np.testing.assert_allclose(cmd,[1.0,0.1,0.2])
    assert not reset and push and follow
    teleop.on_key(KeyboardTeleop.KEY_HOME)
    teleop.on_key(KeyboardTeleop.KEY_DELETE)
    cmd,reset,push,follow=teleop.snapshot()
    np.testing.assert_allclose(cmd,[0.0,0.0,0.0])
    assert reset and not push and not follow


def test_wireless_remote_pack_and_decode_roundtrip():
    from deploy.common.remote_controller import KeyMap, RemoteController, pack_wireless_remote, velocity_to_sticks
    from deploy.common.runtime import remote_velocity_command
    lx, ly, rx, ry = velocity_to_sticks((0.8, -0.3, 0.5))
    payload = pack_wireless_remote(buttons=(KeyMap.start, KeyMap.A), lx=lx, ly=ly, rx=rx, ry=ry)
    assert len(payload) == 40
    remote = RemoteController()
    remote.set(payload)
    assert remote.button[KeyMap.start] == 1 and remote.button[KeyMap.A] == 1 and remote.button[KeyMap.select] == 0
    np.testing.assert_allclose(remote_velocity_command(remote), [0.8, -0.3, 0.5], atol=1e-5)


def test_sim_bridge_hardware_mapping_roundtrip_with_signs_and_offsets():
    from types import SimpleNamespace
    from simulation.sdk_sim_bridge import hardware_cmd_to_policy_torque, policy_to_hardware_state
    hw = {
        "motor_indices": [34, 2, 19, 0, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 22, 23],
        "motor_signs": [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
        "position_offsets": [0.1 * (i - 7) for i in range(16)],
    }
    q_policy = np.linspace(-0.8, 0.8, 16)
    dq_policy = np.linspace(-3.0, 3.0, 16)
    q_hw, dq_hw = policy_to_hardware_state(q_policy, dq_policy, hw)
    signs = np.asarray(hw["motor_signs"])
    offsets = np.asarray(hw["position_offsets"])
    np.testing.assert_allclose(signs * (q_hw - offsets), q_policy, atol=1e-12)
    np.testing.assert_allclose(signs * dq_hw, dq_policy, atol=1e-12)

    limits = np.full(16, 100.0)
    motor_cmds = [SimpleNamespace(mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0) for _ in range(35)]
    desired_tau = np.linspace(-12.0, 12.0, 16)
    for j, idx in enumerate(hw["motor_indices"]):
        motor_cmds[idx] = SimpleNamespace(mode=1, q=0.0, dq=0.0, tau=float(signs[j] * desired_tau[j]), kp=0.0, kd=0.0)
    tau_out, is_damp = hardware_cmd_to_policy_torque(motor_cmds, q_policy, dq_policy, hw, limits)
    np.testing.assert_allclose(tau_out, desired_tau, atol=1e-12)
    assert not is_damp

    damping_kd = np.full(16, 2.5)
    for j, idx in enumerate(hw["motor_indices"]):
        motor_cmds[idx] = SimpleNamespace(mode=1, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=float(damping_kd[j]))
    tau_damp, is_damp = hardware_cmd_to_policy_torque(motor_cmds, q_policy, dq_policy, hw, limits)
    np.testing.assert_allclose(tau_damp, -damping_kd * dq_policy, atol=1e-12)
    assert is_damp


def test_sim_bridge_safety_guards_remain_isolated_from_real_hardware(tmp_path):
    import yaml
    sim_hw_path = ROOT / "deploy/configs/hardware.sim.yaml"
    # Real mode rejects loopback.
    r1 = subprocess.run([sys.executable, "deploy/python/sim_to_real.py", "--policy", "missing.onnx",
                         "--hardware", str(sim_hw_path), "--interface", "lo"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r1.returncode != 0
    # Real mode rejects sim_only hardware config on non-loopback interface.
    r2 = subprocess.run([sys.executable, "deploy/python/sim_to_real.py", "--policy", "missing.onnx",
                         "--hardware", str(sim_hw_path), "--interface", "eth0"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r2.returncode != 0 and "sim_only" in r2.stderr and "unitree_sdk2py" not in r2.stderr
    # --sim-bridge rejects physical interface and domain 0.
    r3 = subprocess.run([sys.executable, "deploy/python/sim_to_real.py", "--policy", "missing.onnx",
                         "--hardware", str(sim_hw_path), "--interface", "eth0", "--sim-bridge"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r3.returncode != 0 and "--interface lo" in r3.stderr
    r4 = subprocess.run([sys.executable, "deploy/python/sim_to_real.py", "--policy", "missing.onnx",
                         "--hardware", str(sim_hw_path), "--interface", "lo", "--sim-bridge", "--domain-id", "0"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r4.returncode != 0 and "non-zero" in r4.stderr
    # --sim-bridge rejects a non-sim hardware config even if verified: true.
    non_sim_hw = yaml.safe_load(sim_hw_path.read_text())
    non_sim_hw["sim_only"] = False
    non_sim_path = tmp_path / "real_verified.yaml"
    non_sim_path.write_text(yaml.safe_dump(non_sim_hw))
    r5 = subprocess.run([sys.executable, "deploy/python/sim_to_real.py", "--policy", "missing.onnx",
                         "--hardware", str(non_sim_path), "--interface", "lo", "--sim-bridge"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r5.returncode != 0 and "sim_only: true" in r5.stderr and "unitree_sdk2py" not in r5.stderr
    # Bridge itself refuses physical interface or domain 0.
    r6 = subprocess.run([sys.executable, "simulation/sdk_sim_bridge.py", "--interface", "eth0", "--headless"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r6.returncode != 0
    r7 = subprocess.run([sys.executable, "simulation/sdk_sim_bridge.py", "--domain-id", "0", "--headless"],
                        cwd=ROOT, capture_output=True, text=True)
    assert r7.returncode != 0


def test_virtual_remote_teleop_buttons_sticks_and_gantry():
    from deploy.common.remote_controller import KeyMap
    from simulation.sdk_sim_bridge import VirtualRemoteTeleop
    teleop = VirtualRemoteTeleop()
    teleop.on_key(VirtualRemoteTeleop.KEY_COMMA)
    teleop.on_key(VirtualRemoteTeleop.KEY_F9)
    teleop.on_key(VirtualRemoteTeleop.KEY_UP)
    cmd, buttons, reset, push, follow, gantry = teleop.snapshot()
    np.testing.assert_allclose(cmd, [0.2, 0.0, 0.0])
    assert KeyMap.start in buttons and gantry and follow and not reset and not push
    teleop.on_key(VirtualRemoteTeleop.KEY_PERIOD)
    _, buttons, *_ = teleop.snapshot()
    assert KeyMap.A in buttons
    teleop.on_key(VirtualRemoteTeleop.KEY_SLASH)
    cmd, buttons, *_ = teleop.snapshot()
    np.testing.assert_allclose(cmd, [0.0, 0.0, 0.0])
    assert KeyMap.select in buttons


def test_pack_motor_commands_pd_and_tau_modes():
    from types import SimpleNamespace
    from simulation.sdk_sim_bridge import hardware_cmd_to_policy_torque
    from deploy.python.sim_to_real import pack_motor_commands

    cfg = load_config()
    hw = {
        "motor_indices": [34, 2, 19, 0, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 22, 23],
        "motor_signs": [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
        "position_offsets": [0.1 * (i - 7) for i in range(16)],
        "motor_modes": [1] * 16,
    }
    q = np.linspace(-0.4, 0.4, 16)
    dq = np.linspace(-2.0, 2.0, 16)
    q_des = np.linspace(-0.2, 0.5, 16)
    dq_des = np.linspace(-3.0, 3.0, 16)
    limits = np.asarray(cfg["torque_limits"], dtype=float)
    make_cmds = lambda: [SimpleNamespace(mode=0, q=9.0, dq=9.0, tau=9.0, kp=9.0, kd=9.0) for _ in range(35)]

    # Idle before pressing Start
    cmds_idle = make_cmds()
    pack_motor_commands(cmds_idle, cfg, hw, q, dq, q_des, dq_des, limits, active=False, control_mode="pd")
    for j, idx in enumerate(hw["motor_indices"]):
        c = cmds_idle[idx]
        assert c.mode == 1 and c.q == 0.0 and c.dq == 0.0 and c.kp == 0.0 and c.kd == 0.0 and c.tau == 0.0

    # Motor-side PD mode (default)
    cmds_pd = make_cmds()
    pack_motor_commands(cmds_pd, cfg, hw, q, dq, q_des, dq_des, limits, active=True, control_mode="pd")
    signs = np.asarray(hw["motor_signs"], dtype=float)
    offsets = np.asarray(hw["position_offsets"], dtype=float)
    for j, idx in enumerate(hw["motor_indices"]):
        c = cmds_pd[idx]
        assert c.mode == 1 and c.tau == 0.0
        assert c.kp == cfg["rl_kp"][j] and c.kd == cfg["rl_kd"][j]
        if j >= 12:
            assert c.q == 0.0 and np.isclose(c.dq, signs[j] * dq_des[j])
        else:
            assert np.isclose(c.q, signs[j] * q_des[j] + offsets[j])
            assert np.isclose(c.dq, signs[j] * dq_des[j])
    expected_unclipped = np.asarray(cfg["rl_kp"]) * (q_des - q) + np.asarray(cfg["rl_kd"]) * (dq_des - dq)
    expected_unclipped[12:] = np.asarray(cfg["rl_kd"])[12:] * (dq_des[12:] - dq[12:])
    tau_from_pd, is_damp = hardware_cmd_to_policy_torque(cmds_pd, q, dq, hw, np.full(16, 1e6))
    np.testing.assert_allclose(tau_from_pd, expected_unclipped, atol=1e-12)
    assert not is_damp

    # Host-side clipped tau mode
    cmds_tau = make_cmds()
    pack_motor_commands(cmds_tau, cfg, hw, q, dq, q_des, dq_des, limits, active=True, control_mode="tau")
    for idx in hw["motor_indices"]:
        c = cmds_tau[idx]
        assert c.q == 0.0 and c.dq == 0.0 and c.kp == 0.0 and c.kd == 0.0
    tau_from_tau, _ = hardware_cmd_to_policy_torque(cmds_tau, q, dq, hw, np.full(16, 1e6))
    np.testing.assert_allclose(tau_from_tau, np.clip(pd_torque(cfg, q, dq, q_des, dq_des), -limits, limits), atol=1e-12)

    # Non-finite target rejected in PD mode
    bad_q = q_des.copy()
    bad_q[0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite motor target"):
        pack_motor_commands(make_cmds(), cfg, hw, q, dq, bad_q, dq_des, limits, active=True, control_mode="pd")


def test_remote_switcher_trigger_safety_and_cmd(tmp_path):
    from types import SimpleNamespace
    from deploy.common.remote_controller import KeyMap, RemoteController, pack_wireless_remote
    from deploy.remote_switcher import (
        build_control_cmd,
        check_entry_safety,
        is_stop_pressed,
        is_trigger_pressed,
    )

    def make_remote(buttons):
        rc = RemoteController()
        rc.set(pack_wireless_remote(buttons=buttons))
        return rc

    assert is_trigger_pressed(make_remote((KeyMap.R1, KeyMap.start)), "r1+start")
    assert not is_trigger_pressed(make_remote((KeyMap.start,)), "r1+start")
    assert not is_trigger_pressed(make_remote((KeyMap.L2, KeyMap.A)), "r1+start")
    assert is_trigger_pressed(make_remote((KeyMap.R1, KeyMap.A)), "r1+a")
    assert is_trigger_pressed(make_remote((KeyMap.L1, KeyMap.Y)), "l1+y")
    assert is_trigger_pressed(make_remote((KeyMap.F1,)), "f1")

    assert is_stop_pressed(make_remote((KeyMap.select,)))
    assert is_stop_pressed(make_remote((KeyMap.L1, KeyMap.X)))
    assert not is_stop_pressed(make_remote((KeyMap.L1, KeyMap.Y)))

    hw = {
        "mode_machine": 2,
        "mode_pr": 0,
        "motor_indices": list(range(16)),
        "motor_modes": [1] * 16,
    }
    def make_state(tilt_deg=0.0, dq0=0.0, mode_machine=2, motor_mode=1):
        rad = np.deg2rad(tilt_deg)
        quat = [float(np.cos(rad / 2.0)), float(np.sin(rad / 2.0)), 0.0, 0.0]
        motors = [SimpleNamespace(mode=motor_mode, q=0.0, dq=0.0) for _ in range(35)]
        motors[0].dq = dq0
        return SimpleNamespace(
            mode_machine=mode_machine,
            mode_pr=0,
            motor_state=motors,
            imu_state=SimpleNamespace(quaternion=quat),
        )

    assert check_entry_safety(make_state(), hw)[0] is True
    assert check_entry_safety(make_state(tilt_deg=20.0), hw)[0] is False
    assert check_entry_safety(make_state(tilt_deg=20.0), hw, sim_bridge=True)[0] is True
    assert check_entry_safety(make_state(dq0=1.5), hw)[0] is False
    assert check_entry_safety(make_state(mode_machine=5), hw)[0] is False
    assert check_entry_safety(make_state(motor_mode=0), hw)[0] is False

    args = SimpleNamespace(
        control_bin=tmp_path / "as2w_control",
        policy=tmp_path / "policy.onnx",
        config=tmp_path / "policy.yaml",
        hardware=tmp_path / "hardware.local.yaml",
        interface="enp131s0",
        control_mode="pd",
        command_source="remote",
        sim_bridge=False,
        domain_id=None,
        no_auto_enter=False,
    )
    cmd = build_control_cmd(args, trace_path=tmp_path / "t.jsonl")
    for flag in ("--execute", "--takeover", "--hold-current", "--auto-enter", "--control-mode", "pd"):
        assert flag in cmd
    assert cmd[cmd.index("--seconds") + 1] == "0"
    assert cmd[cmd.index("--policy-seconds") + 1] == "0"


@pytest.mark.sdk
@pytest.mark.skipif(importlib.util.find_spec("unitree_sdk2py") is None, reason="unitree_sdk2py not installed")
def test_two_process_dds_bridge_roundtrip_with_synthetic_policy(policy, tmp_path):
    import time
    import yaml
    hw = yaml.safe_load((ROOT / "deploy/configs/hardware.sim.yaml").read_text())
    hw["settle_seconds"] = 0.5
    hw_path = tmp_path / "hardware.fast.sim.yaml"
    hw_path.write_text(yaml.safe_dump(hw))
    bridge = subprocess.Popen(
        [sys.executable, "simulation/sdk_sim_bridge.py", "--hardware", str(hw_path),
         "--headless", "--auto-sequence", "--domain-id", "23", "--seconds", "3.0"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    time.sleep(0.35)
    ctrl = subprocess.Popen(
        [sys.executable, "deploy/python/sim_to_real.py", "--policy", str(policy),
         "--hardware", str(hw_path), "--interface", "lo", "--sim-bridge",
         "--domain-id", "23", "--execute", "--command-source", "remote", "--seconds", "3.0"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    c_out, c_err = ctrl.communicate(timeout=15)
    b_out, b_err = bridge.communicate(timeout=15)
    assert ctrl.returncode == 0, c_err
    assert bridge.returncode == 0, b_err
    ctrl_summary = json.loads([line for line in c_out.splitlines() if line.startswith("[SUMMARY] ")][-1][10:])
    bridge_summary = json.loads([line for line in b_out.splitlines() if line.startswith("[BRIDGE_SUMMARY] ")][-1][17:])
    assert ctrl_summary["control_mode"] == "pd"
    assert ctrl_summary["started_settle"] and ctrl_summary["policy_enabled"] and ctrl_summary["stopped_by_select"]
    assert ctrl_summary["inferred_steps"] > 10 and ctrl_summary["published_cmds"] > 100
    assert bridge_summary["rx_cmds"] > 100 and bridge_summary["crc_errors"] == 0 and bridge_summary["finite_state"]
