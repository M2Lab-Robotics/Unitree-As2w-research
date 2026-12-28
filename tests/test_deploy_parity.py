"""End-to-end deploy/check.py verification without robot communication."""
import hashlib
import json
import shutil
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from deploy.check import TEST_BIN, check, sample_states
from deploy.common.config import DEFAULT_CONFIG, config_digest, load_config


@pytest.fixture(params=[1, 6])
def bundle(tmp_path, request):
    frames = request.param
    width = frames * 57
    # Every frame contributes differently to all sixteen channels, including wheel commands.
    weights = np.random.default_rng(9).normal(0, .012, (width, 16)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weights"], ["y"])], "parity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, width])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])],
        initializer=[numpy_helper.from_array(weights, "weights")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / "policy.onnx"
    onnx.save(model, path)
    shutil.copyfile(DEFAULT_CONFIG, tmp_path / "policy.yaml")
    metadata = dict(config_sha256=config_digest(load_config()),
                    policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if frames > 1:
        metadata.update(history_frames=frames, inputs=width, outputs=16,
                        history_order="newest_to_oldest", history_initialization="repeat_first_frame")
    path.with_suffix(".json").write_text(json.dumps(metadata))
    return tmp_path, frames


def test_offline_check(bundle):
    directory, frames = bundle
    result = check(directory)
    assert result["input_size"] == 57 * frames
    assert result["samples"] == 11
    if TEST_BIN.is_file():
        assert result["cpp"] == "passed"
        assert max(result["max_abs_error"].values()) < 1e-5
    else:
        assert result["cpp"].startswith("skipped")


@pytest.mark.skipif(not TEST_BIN.is_file(), reason="Build C++ tools for cross-runtime rejection tests")
def test_both_backends_reject_inconsistent_metadata(bundle):
    directory, frames = bundle
    path = directory / "policy.json"
    metadata = json.loads(path.read_text())
    cases = [{"inputs": 342 if frames == 1 else 57}, {"history_frames": True}, {"outputs": 15}]
    if frames == 6:
        cases.extend([{"history_order": "oldest_to_newest"}, {"history_initialization": "zero"},
                      {"inputs": None}, {"history_frames": None}])
    for changes in cases:
        path.write_text(json.dumps({k: v for k, v in (metadata | changes).items() if v is not None}))
        with pytest.raises(ValueError):
            check(directory)
        proc = subprocess.run([TEST_BIN, "--json", directory], input=json.dumps([next(sample_states(load_config()))]), text=True, timeout=10)
        assert proc.returncode > 0


SHADOW = TEST_BIN.with_name("as2w_shadow")


@pytest.mark.skipif(not SHADOW.is_file(), reason="Build C++ shadow for offline replay")
def test_shadow_directory_replay_without_dds(bundle):
    directory, frames = bundle
    trace = directory / "states.jsonl"
    state = next(sample_states(load_config()))
    row = dict(q_by_sdk_index=state["q"], dq_by_sdk_index=state["dq"],
               quaternion_raw=state["quaternion"], gyroscope_raw=state["gyro"])
    trace.write_text(json.dumps(row) + "\n")
    proc = subprocess.run([SHADOW, "--policy", directory, "--hardware",
                           DEFAULT_CONFIG.with_name("hardware.sim.yaml"), "--replay", trace],
                          check=True, timeout=10, text=True, stdout=subprocess.PIPE)
    summary = json.loads(proc.stdout.split("[SUMMARY] ")[-1])
    assert summary["commands_published"] == 0
    assert summary["history_frames"] == frames
    assert summary["input_size"] == frames * 57
