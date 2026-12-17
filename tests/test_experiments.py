"""Check experiment routing without Isaac Lab, a GPU or actual model weights."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

import pytest

import as2w
from training.scripts.cli_args import add_rsl_rl_args, update_rsl_rl_cfg


def test_training_label_reaches_runner_and_cli_overrides_yaml():
    args = Namespace(exp="v1_flat_mlp", dual=True, gpus=None, num_envs=8, iterations=2)
    command = as2w.train_command(args, as2w.experiment_config(args.exp))
    assert command[1] == "training/run_distributed.sh"
    assert command[command.index("--num_envs") + 1] == "8"
    assert command[command.index("--max_iterations") + 1] == "2"
    assert "agent.algorithm.learning_rate=0.001" in command
    parser = ArgumentParser()
    add_rsl_rl_args(parser)
    overrides, _ = parser.parse_known_args(command[2:])
    agent = update_rsl_rl_cfg(Namespace(experiment_name="as2w_flat", logger="tensorboard"), overrides)
    assert agent.experiment_name == args.exp

    args.gpus = "0,4"
    selected = as2w.train_command(args, as2w.experiment_config(args.exp))
    assert selected[2:4] == ["--gpus", "0,4"]
    assert selected[4:] == command[2:]

    args.gpus = "0,0"
    with pytest.raises(ValueError, match="两个不同"):
        as2w.train_command(args, as2w.experiment_config(args.exp))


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
