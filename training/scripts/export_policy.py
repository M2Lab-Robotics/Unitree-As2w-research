"""Export a local AS2W PPO actor and its inference contract."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]
from deploy.common.config import HISTORY_FRAMES, load_config, config_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to checkpoint's params/deploy.yaml snapshot")
    args = parser.parse_args()
    config_path = args.config or args.checkpoint.parent / "params/deploy.yaml"
    cfg = load_config(config_path)
    import torch
    from loco_rl.modules.actor_critic import build_mlp
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "obs_norm_state_dict" in checkpoint:
        raise ValueError("Export does not support learned observation normalization")
    weights = checkpoint["model_state_dict"]
    cts = "student_encoder.0.weight" in weights
    history_frames = HISTORY_FRAMES if cts or "encoder.0.weight" in weights else 1
    frame_size = cfg["num_observations"]
    input_size = history_frames * frame_size
    output_size = cfg["num_of_dofs"]
    if cts:
        from loco_rl.modules.cts_actor_critic import CTSActorCritic

        actor = CTSActorCritic(
            input_size, 255, output_size, actor_hidden_dims=cfg["actor_hidden_dims"],
            activation=cfg["activation"], latent_norm=checkpoint["cts_norm"],
        )
        for name in ("actor", "student_encoder"):
            prefix = name + "."
            getattr(actor, name).load_state_dict({
                key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)
            })
        # Only the student's forward graph is traced.
    elif history_frames > 1:
        from loco_rl.modules.history_actor_critic import HistoryActorCritic

        expected_output = HistoryActorCritic.velocity_size + HistoryActorCritic.latent_size
        encoder_weights = [
            (int(parts[1]), value)
            for key, value in weights.items()
            if (parts := key.split("."))[0] == "encoder" and len(parts) == 3 and parts[1].isdigit() and parts[2] == "weight"
        ]
        if not encoder_weights:
            raise ValueError("History checkpoint is missing encoder linear layer weights")
        encoder_weights.sort(key=lambda item: item[0])
        if encoder_weights[0][1].shape[1] != input_size:
            raise ValueError(
                f"History encoder input dim {encoder_weights[0][1].shape[1]} != expected {input_size}"
            )
        if encoder_weights[-1][1].shape[0] != expected_output:
            raise ValueError(
                f"History encoder output dim {encoder_weights[-1][1].shape[0]} != expected {expected_output}"
            )
        policy = HistoryActorCritic(
            input_size, frame_size + HistoryActorCritic.velocity_size, output_size,
            actor_hidden_dims=cfg["actor_hidden_dims"], activation=cfg["activation"],
        )
        for name in ("actor", "encoder"):
            prefix = f"{name}."
            getattr(policy, name).load_state_dict(
                {key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)},
                strict=True,
            )
        actor = policy
    else:
        actor = build_mlp(frame_size, cfg["actor_hidden_dims"], output_size, cfg["activation"])
        actor.load_state_dict({key.removeprefix("actor."): value for key, value in weights.items()
                               if key.startswith("actor.")}, strict=True)
    actor.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, torch.zeros(1, input_size), str(args.output), input_names=["observation"],
                      output_names=["action"], opset_version=17, dynamo=False)
    import numpy as np
    import onnxruntime as ort
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    sample = np.random.default_rng(0).normal(size=(1, input_size)).astype(np.float32)
    with torch.inference_mode():
        expected = actor(torch.from_numpy(sample)).numpy()
    np.testing.assert_allclose(session.run(None,{"observation":sample})[0], expected, rtol=1e-4, atol=1e-5)
    metadata = {
        "contract": cfg["contract"], "config_sha256": config_digest(cfg),
        "policy_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "inputs": input_size, "outputs": output_size,
    }
    if history_frames > 1:
        metadata.update(history_frames=history_frames, history_order="newest_to_oldest",
                        history_initialization="repeat_first_frame")
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copyfile(config_path, args.output.with_suffix(".yaml"))
    print(f"Exported and compared PyTorch/ONNX outputs: {args.output}")


if __name__ == "__main__":
    main()
