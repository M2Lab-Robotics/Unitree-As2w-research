"""Two-worker contract tests: gradients, global statistics, PPO, resume and export.

CPU: .venv-train/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
    training/scripts/check_distributed.py --cpu --output /tmp/as2w-ddp-cpu
GPU: same command without --cpu. No Isaac engine is started by this script.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]
import torch
import torch.distributed as dist
import yaml
from deploy.common.config import load_config
from loco_rl.distributed import (
    average_gradients, broadcast_module, global_standardize, assert_synchronized,
)
from loco_rl.runners import OnPolicyRunner


class TensorEnv:
    num_envs, num_actions, max_episode_length, step_dt = 8, 16, 8, 0.02
    cfg = SimpleNamespace()

    def __init__(self, device, rank):
        self.device, self.rank, self.unwrapped = device, rank, self
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.obs = torch.zeros(self.num_envs, 57, device=device) + rank * 0.1

    def get_observations(self):
        return self.obs, {"observations": {"critic": self.obs}}

    def step(self, actions):
        self.obs = torch.randn(self.num_envs, 57, device=self.device) * 0.1 + self.rank * 0.1
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= self.max_episode_length
        self.episode_length_buf[dones] = 0
        return self.obs, -actions.square().mean(-1), dones, {
            "observations": {"critic": self.obs},
            # Different metric keys per rank exercise safe metric aggregation.
            "log": {f"rank_{self.rank}/metric": float(self.rank + 1)},
        }


def digest_optimizer(optimizer):
    digest = hashlib.sha256()
    for state in optimizer.state.values():
        for key, value in sorted(state.items()):
            digest.update(key.encode())
            if isinstance(value, torch.Tensor):
                assert torch.isfinite(value).all()
                digest.update(value.detach().cpu().numpy().tobytes())
            else:
                digest.update(repr(value).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    local_rank = int(os.environ["LOCAL_RANK"])
    device = "cpu" if args.cpu else f"cuda:{local_rank}"
    if not args.cpu:
        torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world == 2, "This acceptance script expects exactly two workers"
        torch.manual_seed(100 + rank)
        # Global moments must match normalization of the combined samples.
        sample = torch.arange(rank * 4, (rank + 1) * 4, device=device, dtype=torch.float)
        actual = global_standardize(sample)
        all_samples = torch.arange(8, device=device, dtype=torch.float)
        expected = ((all_samples - all_samples.mean()) / (all_samples.std() + 1e-8))[rank * 4:(rank + 1) * 4]
        torch.testing.assert_close(actual, expected)
        # Opposite and unequal local gradients distinguish average-before-clip
        # from clipping each worker independently.
        module = torch.nn.Linear(1, 1, bias=False, device=device)
        module.weight.data.zero_()
        broadcast_module(module)
        x = torch.ones(1, 1, device=device)
        target = torch.tensor([[10.0 if rank == 0 else -2.0]], device=device)
        (module(x) - target).square().mean().backward()
        average_gradients(module)
        torch.testing.assert_close(module.weight.grad, torch.tensor([[-8.0]], device=device))
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        torch.testing.assert_close(module.weight.grad, torch.tensor([[-1.0]], device=device))
        # A non-finite gradient on one worker must abort both before optimizer.step.
        module.weight.grad.fill_(float("nan") if rank == 1 else 1.0)
        try:
            average_gradients(module)
        except FloatingPointError:
            pass
        else:
            raise AssertionError("Non-finite gradients were not rejected collectively")

        cfg = load_config()
        runner_cfg = {
            "policy": {"class_name": "ActorCritic", "actor_hidden_dims": cfg["actor_hidden_dims"],
                       "critic_hidden_dims": [512, 256, 128], "activation": cfg["activation"], "init_noise_std": 1.0},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2,
                          "schedule": "adaptive", "desired_kl": 0.01},
            "num_steps_per_env": 24, "save_interval": 1, "empirical_normalization": False,
            "logger": "tensorboard",
        }
        output = args.output.resolve()
        runner = OnPolicyRunner(
            TensorEnv(device, rank), copy.deepcopy(runner_cfg), str(output), device, distributed=True,
        )
        before = [p.detach().clone() for p in runner.alg.actor_critic.parameters()]
        # Deliberately different old distributions force local KL decisions to
        # disagree if the adaptive scheduler forgets the cross-worker reduction.
        original_act = runner.alg.act
        def shifted_old_distribution(obs, critic_obs):
            actions = original_act(obs, critic_obs)
            if rank == 1:
                runner.alg.transition.action_mean = runner.alg.transition.action_mean + 0.3
            return actions
        runner.alg.act = shifted_old_distribution
        runner.learn(2)
        runner.alg.act = original_act
        assert any(not torch.equal(a,b) for a,b in zip(before,runner.alg.actor_critic.parameters()))
        fingerprints = [None] * world
        dist.all_gather_object(fingerprints, (digest_optimizer(runner.alg.optimizer), runner.alg.learning_rate))
        assert fingerprints[0] == fingerprints[1], fingerprints
        if rank == 0:
            runner.writer.close()
            (output / "params").mkdir(exist_ok=True)
            (output / "params/deploy.yaml").write_text(yaml.safe_dump(cfg))
            events = list(output.glob("events.out.tfevents.*"))
            assert len(events) == 1, events
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            event_log = EventAccumulator(str(output)).Reload()
            assert {"rank_0/metric", "rank_1/metric"}.issubset(event_log.Tags()["scalars"])
        dist.barrier()
        resumed = OnPolicyRunner(
            TensorEnv(device, rank), copy.deepcopy(runner_cfg), str(output / "resume"), device, distributed=True,
        )
        resumed.load(str(output / "model_1.pt"))
        assert resumed.current_learning_iteration == 2
        assert resumed.alg.learning_rate == runner.alg.learning_rate
        resumed.learn(1)
        assert_synchronized(resumed.alg.actor_critic)
        fingerprints = [None] * world
        dist.all_gather_object(fingerprints, digest_optimizer(resumed.alg.optimizer))
        assert fingerprints[0] == fingerprints[1]
        if rank == 0:
            resumed.writer.close()
            ckpt = torch.load(output / "resume/model_2.pt", weights_only=True, map_location="cpu")
            assert ckpt["distributed"]["total_timesteps"] == 3 * world * 8 * 24
            (output / "resume/params").mkdir(exist_ok=True)
            (output / "resume/params/deploy.yaml").write_text(yaml.safe_dump(cfg))
            subprocess.run([sys.executable, str(ROOT / "training/scripts/export_policy.py"),
                            str(output / "resume/model_2.pt"), "--output", str(output / "policy.onnx")], check=True)
            (output / "result.json").write_text(json.dumps({"world_size": world, "device": device,
                "gradient_reference": "PASS", "global_normalization": "PASS", "nonfinite_guard": "PASS",
                "parameter_optimizer_lr_sync": "PASS", "resume": "PASS", "single_writer": "PASS",
                "onnx_export": "PASS"}, indent=2) + "\n")
            print("PASS: distributed gradient/global statistics/PPO/optimizer/LR/resume/logging/ONNX", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
