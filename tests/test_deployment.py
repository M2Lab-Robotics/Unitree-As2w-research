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

from deploy.common.runtime import (ROOT, load_config, config_digest, PolicyRuntime,
                                   gravity_in_body, pd_torque, validate_hardware)


@pytest.fixture
def policy(tmp_path):
    cfg = load_config()
    # Synthetic constant outputs exercise all legs and wheels; not a trained controller.
    bias = np.arange(16, dtype=np.float32)/32
    graph = helper.make_graph([
        helper.make_node("MatMul", ["observation", "weight"], ["linear"]),
        helper.make_node("Add", ["linear", "bias"], ["action"]),
    ], "synthetic-test-only", [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1,57])],
       [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1,16])],
       initializer=[numpy_helper.from_array(np.zeros((57,16),np.float32),"weight"),
                    numpy_helper.from_array(bias,"bias")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("",17)])
    model.ir_version = 9
    path = tmp_path/"synthetic.onnx"
    onnx.save(model, path)
    path.with_suffix(".json").write_text(json.dumps({
        "config_sha256":config_digest(cfg), "policy_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}))
    return path


def test_gravity_matches_mujoco_rotation():
    rng = np.random.default_rng(4)
    for _ in range(20):
        q = rng.normal(size=4);q /= np.linalg.norm(q)
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix,q)
        np.testing.assert_allclose(gravity_in_body(q),matrix.reshape(3,3).T@[0,0,-1],atol=1e-6)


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
    result=subprocess.run([sys.executable,"deploy/sim_to_real.py","--policy","missing.onnx",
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
    result=subprocess.run([sys.executable,"deploy/sim_to_sim.py","--policy",str(policy),
                           "--headless","--seconds","2"],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    report=json.loads(result.stdout)
    assert report["steps"]==1000 and report["finite_state"] and report["max_contacts"]>0


def test_scene_without_keyframes_and_passive_mode():
    from deploy.sim_to_sim import load_scene
    cfg=load_config()
    model,data=load_scene(cfg)
    assert model.nkey == 0
    assert data.qpos[2] == 0.6
    np.testing.assert_allclose([data.qpos[model.joint(n).qposadr[0]] for n in cfg["joint_names"]],
                               cfg["default_dof_pos"])
    result=subprocess.run([sys.executable,"deploy/sim_to_sim.py","--passive",
                           "--headless","--seconds","0.2"],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)["passive"] is True


def test_terrain_override_preserves_contract():
    from deploy.sim_to_sim import load_scene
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
    from deploy.sim_to_sim import base_angular_velocity, load_scene
    cfg=load_config()
    model,data=load_scene(cfg)
    base=model.body(cfg["base_link"]).id
    data.qvel[5]=1.0  # pure yaw rate around base_link +Z
    mujoco.mj_forward(model,data)
    np.testing.assert_allclose(base_angular_velocity(model,data,base),[0.0,0.0,1.0],atol=1e-6)


def test_keyboard_teleop_updates_clamps_and_resets():
    from deploy.sim_to_sim import KeyboardTeleop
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
