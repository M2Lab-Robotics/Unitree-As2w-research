"""Export the local feedforward PPO actor and its deployment contract."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deploy.common.runtime import load_config, config_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to checkpoint's params/deploy.yaml snapshot")
    args = parser.parse_args()
    config_path = args.config or args.checkpoint.parent / "params/deploy.yaml"
    cfg = load_config(config_path)
    import torch
    from deploy.common.model_actor_critic import ActorCritic
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "obs_norm_state_dict" in checkpoint:
        raise ValueError("This baseline exporter does not support learned observation normalization")
    actor = ActorCritic(num_actor_obs=57, num_actions=16,
                        actor_hidden_dims=cfg["actor_hidden_dims"], activation=cfg["activation"]).actor
    weights = {key.removeprefix("actor."): value for key, value in checkpoint["model_state_dict"].items()
               if key.startswith("actor.")}
    actor.load_state_dict(weights, strict=True)
    actor.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, torch.zeros(1, 57), str(args.output), input_names=["observation"],
                      output_names=["action"], opset_version=17, dynamo=False)
    import numpy as np
    import onnxruntime as ort
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    sample = np.random.default_rng(0).normal(size=(1,57)).astype(np.float32)
    with torch.inference_mode():
        expected = actor(torch.from_numpy(sample)).numpy()
    np.testing.assert_allclose(session.run(None,{"observation":sample})[0], expected, rtol=1e-4, atol=1e-5)
    args.output.with_suffix(".json").write_text(json.dumps({
        "contract": cfg["contract"], "config_sha256": config_digest(cfg),
        "policy_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "inputs": 57, "outputs": 16,
    }, indent=2)+"\n")
    import shutil
    shutil.copyfile(config_path, args.output.with_suffix(".yaml"))
    print(f"Exported and compared PyTorch/ONNX outputs: {args.output}")


if __name__ == "__main__":
    main()
