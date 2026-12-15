"""CPU smoke test: PPO update -> checkpoint -> ONNX (no robot physics)."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]
import numpy as np
import torch
import yaml
from loco_rl.runners import OnPolicyRunner
from deploy.common.config import load_config
from deploy.common.runtime import PolicyRuntime


class TensorEnv:
    """Synthetic vector environment to exercise the actual runner, not Isaac."""
    num_envs = 8
    num_actions = 16
    device = "cpu"
    max_episode_length = 8
    cfg = SimpleNamespace()
    step_dt = 0.02

    def __init__(self):
        self.unwrapped = self
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.obs = torch.zeros(self.num_envs, 57)

    def get_observations(self):
        return self.obs, {"observations": {"critic": self.obs}}

    def step(self, actions):
        self.obs = torch.randn(self.num_envs, 57) * 0.1
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= self.max_episode_length
        self.episode_length_buf[dones] = 0
        return self.obs, -actions.square().mean(dim=-1), dones, {"observations": {"critic": self.obs}}


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    cfg = load_config()
    runner_cfg = {
        "policy": {"class_name": "ActorCritic", "actor_hidden_dims": cfg["actor_hidden_dims"],
                   "critic_hidden_dims": [512, 256, 128], "activation": cfg["activation"], "init_noise_std": 1.0},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 4},
        "num_steps_per_env": 24, "save_interval": 1, "empirical_normalization": False,
        "logger": "tensorboard",
    }
    with tempfile.TemporaryDirectory(prefix="as2w-ppo-") as temporary:
        out = Path(temporary)
        runner = OnPolicyRunner(TensorEnv(), runner_cfg, log_dir=str(out), device="cpu")
        before = [p.detach().clone() for p in runner.alg.actor_critic.actor.parameters()]
        runner.learn(1)
        after = list(runner.alg.actor_critic.actor.parameters())
        assert any(not torch.equal(a,b) for a,b in zip(before, after)), "Actor weights did not update"
        assert all(torch.isfinite(p).all() for p in after)
        (out / "params").mkdir()
        (out / "params/deploy.yaml").write_text(yaml.safe_dump(cfg))
        policy = out / "policy.onnx"
        subprocess.run([sys.executable, str(ROOT / "training/scripts/export_policy.py"),
                        str(out / "model_0.pt"), "--output", str(policy)], check=True)
        runtime = PolicyRuntime(policy, cfg)
        assert np.isfinite(runtime.session.run(None, {runtime.input_name: np.zeros((1,57),np.float32)})[0]).all()
        runner.writer.close()
    print("PASS: CPU PPO参数更新、检查点保存、ONNX导出与部署加载；未测试Isaac物理训练。")


if __name__ == "__main__":
    main()
