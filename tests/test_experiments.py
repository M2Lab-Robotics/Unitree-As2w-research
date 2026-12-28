"""Check experiment routing without Isaac Lab, a GPU or actual model weights."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import sys

import pytest

import as2w
from training.scripts.cli_args import add_rsl_rl_args, update_rsl_rl_cfg


def test_list_filters_history_but_archived_names_resolve(tmp_path, monkeypatch, capsys):
    configs = tmp_path / "experiments"
    logs = tmp_path / "logs/rsl_rl"
    monkeypatch.setattr(as2w, "ROOT", tmp_path)
    monkeypatch.setattr(as2w, "EXPERIMENTS", configs)
    monkeypatch.setattr(as2w, "LOGS", logs)
    monkeypatch.chdir(tmp_path)
    for directory in (configs / "current", configs / "archive/old"):
        directory.mkdir(parents=True)
        (directory / "config.yaml").write_text(
            "task: AS2W-Test\nplay_task: AS2W-Test-Play\nnum_envs: 1\nmax_iterations: 1\nseed: 42\n"
        )
        (logs / directory.name / "run").mkdir(parents=True)
        policy = tmp_path / "policies" / directory.name / "run/500"
        policy.mkdir(parents=True)
        (policy / "policy.onnx").touch()
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports/policy.onnx").touch()
    monkeypatch.setattr(sys, "argv", ["as2w.py", "list"])
    as2w.main()
    assert capsys.readouterr().out.splitlines() == [
        "实验 current", "训练 logs/rsl_rl/current/run", "策略 policies/current/run/500",
    ]
    monkeypatch.setattr(sys, "argv", ["as2w.py", "list", "--all"])
    as2w.main()
    listing = capsys.readouterr().out
    assert "归档 old" in listing and "训练 logs/rsl_rl/old/run" in listing
    assert "策略 policies/old/run/500" in listing and "策略 exports" in listing
    assert as2w.experiment_config("old")["task"] == "AS2W-Test"
    with pytest.raises(ValueError):
        as2w.experiment_config("archive/old")
    (configs / "old").mkdir()
    (configs / "old/config.yaml").touch()
    with pytest.raises(ValueError, match="归档重复"):
        as2w.experiment_config("old")


def test_reset_curriculum_requires_checkpoint_and_forwards_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(as2w, "LOGS", tmp_path)
    run = tmp_path / "cts-v2-step-a0" / "run"
    run.mkdir(parents=True)
    (run / "model_42.pt").touch()
    argv = ["as2w.py", "--dry-run", "train", "--exp", "cts-v2-step-a0", "--reset-curriculum"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="2"):
        as2w.main()
    assert "--ckpt" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [*argv, "--ckpt", "42"])
    as2w.main()
    command = capsys.readouterr().out
    assert "--reset-curriculum" in command
    assert "--reset_optimizer" not in command


def test_v2_pair_has_same_training_budget_and_ppo():
    a0 = as2w.experiment_config("cts-v2-step-a0")
    a1 = as2w.experiment_config("cts-v2-step-a1")
    assert a0["task"] == "AS2W-CTS-V2-Step-A0-v0"
    assert a1 == {**a0, "task": "AS2W-CTS-V2-Step-A1-v0"}
    assert a0["num_envs"] == 2048 and a0["max_iterations"] == 1500


def test_training_label_reaches_runner_and_cli_overrides_yaml():
    args = Namespace(exp="v1_flat_mlp", dual=True, num_envs=8, iterations=2)
    command = as2w.train_command(args, as2w.experiment_config(args.exp))
    assert command[1] == "training/run_distributed.sh"
    assert command[2:4] == ["--nproc", "2"]
    assert command[command.index("--num_envs") + 1] == "8"
    assert command[command.index("--max_iterations") + 1] == "2"
    assert "agent.algorithm.learning_rate=0.001" in command
    parser = ArgumentParser()
    add_rsl_rl_args(parser)
    overrides, _ = parser.parse_known_args(command[2:])
    agent = update_rsl_rl_cfg(Namespace(experiment_name="as2w_flat", logger="tensorboard"), overrides)
    assert agent.experiment_name == args.exp


def test_same_checkpoint_number_requires_explicit_run(tmp_path, monkeypatch):
    monkeypatch.setattr(as2w, "LOGS", tmp_path)
    args = Namespace(exp="v1_flat_mlp", action="export", run=None, ckpt=500)
    cfg = as2w.experiment_config(args.exp)
    for name in ("morning", "evening"):
        run = tmp_path / args.exp / name
        run.mkdir(parents=True)
        (run / "model_500.pt").touch()
    with pytest.raises(ValueError, match="--run"):
        as2w.checkpoint_command(args, cfg)
    args.run = "evening"
    command = as2w.checkpoint_command(args, cfg)
    assert Path(command[2]) == tmp_path / args.exp / "evening/model_500.pt"
    assert command[-1] == "policies/v1_flat_mlp/evening/500/policy.onnx"


def test_train_supports_multi_gpu_resume_and_rejects_conflicts(tmp_path, monkeypatch):
    monkeypatch.setattr(as2w, "LOGS", tmp_path)
    run = tmp_path / "him-stable" / "2026-12-19_run"
    run.mkdir(parents=True)
    (run / "model_3999.pt").touch()
    cfg = as2w.experiment_config("him-allterrain")
    args = Namespace(
        exp="him-allterrain", dual=False, gpus=6, num_envs=None, iterations=None,
        ckpt=3999, run="2026-12-19_run", resume_exp="him-stable",
        reset_optimizer=True, pretrained=False, run_name="v2_6gpu",
    )
    command = as2w.train_command(args, cfg)
    assert command[:4] == ["bash", "training/run_distributed.sh", "--nproc", "6"]
    assert "--resume" in command
    assert command[command.index("--resume_experiment") + 1] == "him-stable"
    assert command[command.index("--load_run") + 1] == r"2026\-12\-19_run$"
    assert command[command.index("--checkpoint") + 1] == r"model_3999\.pt$"
    assert "--reset_optimizer" in command
    assert command[command.index("--run_name") + 1] == "v2_6gpu"
    assert "agent.algorithm.entropy_coef=0.005" in command

    with pytest.raises(ValueError, match="--ckpt"):
        as2w.train_command(Namespace(exp="him-allterrain", dual=False, gpus=2, num_envs=None,
                                     iterations=None, reset_optimizer=True), cfg)
    with pytest.raises(ValueError, match="--dual"):
        as2w.train_command(Namespace(exp="him-allterrain", dual=True, gpus=6, num_envs=None,
                                     iterations=None), cfg)
    with pytest.raises(ValueError, match="--pretrained"):
        as2w.train_command(Namespace(exp="him-allterrain", dual=False, gpus=1, num_envs=None,
                                     iterations=None, ckpt=3999, run="2026-12-19_run",
                                     resume_exp="him-stable", reset_optimizer=True,
                                     pretrained=True), cfg)

    dual_cmd = as2w.train_command(Namespace(exp="him-allterrain", dual=False, gpus=2,
                                            num_envs=None, iterations=None), cfg)
    assert dual_cmd[:4] == ["bash", "training/run_distributed.sh", "--nproc", "2"]


def test_runtime_env_injects_host_libs_without_duplication(tmp_path, monkeypatch):
    host_libs = tmp_path / ".deps/host-libs/usr/lib/x86_64-linux-gnu"
    runtime_dir = tmp_path / ".deps/runtime"
    host_libs.mkdir(parents=True)
    runtime_dir.mkdir(parents=True)
    monkeypatch.setattr(as2w, "ROOT", tmp_path)

    for action in ("train", "play"):
        env = as2w.runtime_env(action, {"LD_LIBRARY_PATH": "/usr/lib"})
        assert env["LD_LIBRARY_PATH"] == f"{host_libs}:/usr/lib"
        assert env["XDG_RUNTIME_DIR"] == str(runtime_dir)
        # Running twice must not duplicate host_libs.
        env2 = as2w.runtime_env(action, env)
        assert env2["LD_LIBRARY_PATH"].split(":").count(str(host_libs)) == 1

    for action in ("sim", "export"):
        base = {"LD_LIBRARY_PATH": "/usr/lib"}
        env = as2w.runtime_env(action, base)
        assert env == base
        assert "XDG_RUNTIME_DIR" not in env
