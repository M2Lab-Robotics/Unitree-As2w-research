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
    is_v4 = checkpoint.get("v4_contract") == "as2w-perceptive-716-v1"
    cts = (not is_v4) and ("student_encoder.0.weight" in weights)
    history_frames = HISTORY_FRAMES if is_v4 or cts or "encoder.0.weight" in weights else 1
    frame_size = cfg["num_observations"]
    input_size = 716 if is_v4 else history_frames * frame_size
    output_size = cfg["num_of_dofs"]
    if is_v4:
        from loco_rl.modules.perceptive_cts_actor_critic import (
            GRID_ORDERING,
            GRID_SHAPE,
            OBS_DIM,
            V4_CONTRACT,
            PerceptiveCTSActorCritic,
        )

        if input_size != OBS_DIM:
            raise ValueError("Invalid V4 input dimension")
        actor = PerceptiveCTSActorCritic(
            OBS_DIM,
            255,
            output_size,
            actor_hidden_dims=cfg["actor_hidden_dims"],
            activation=cfg["activation"],
            latent_norm=checkpoint["cts_norm"],
            latent_dim=checkpoint.get("v4_latent_dim", 64),
            scan_encoder_type=checkpoint.get("v4_scan_encoder", "cnn"),
            blind=bool(checkpoint.get("v4_blind", False)),
        )
        for name in ("actor", "student_encoder"):
            prefix = name + "."
            getattr(actor, name).load_state_dict(
                {key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)},
                strict=True,
            )
        # Only the student's forward graph is traced.
    elif cts:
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
    rng = np.random.default_rng(0)
    if is_v4:
        base_prop = rng.normal(size=(1, 342)).astype(np.float32)
        s_normal = np.concatenate(
            [base_prop, rng.uniform(-0.5, 0.5, (1, 187)).astype(np.float32), np.ones((1, 187), np.float32)],
            axis=1,
        )
        s_blind = np.concatenate(
            [base_prop, np.zeros((1, 187), np.float32), np.zeros((1, 187), np.float32)],
            axis=1,
        )
        bump_h = np.zeros((1, 187), np.float32)
        bump_h[0, 93] = 0.25
        s_bump = np.concatenate([base_prop, bump_h, np.ones((1, 187), np.float32)], axis=1)
        samples = [s_normal, s_blind, s_bump]
    else:
        samples = [rng.normal(size=(1, input_size)).astype(np.float32)]
    onnx_outputs = []
    for sample in samples:
        with torch.inference_mode():
            expected = actor(torch.from_numpy(sample)).numpy()
        actual = session.run(None, {"observation": sample})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        onnx_outputs.append(actual)
    if is_v4 and actor.blind:
        np.testing.assert_array_equal(onnx_outputs[0], onnx_outputs[1])
        np.testing.assert_array_equal(onnx_outputs[0], onnx_outputs[2])
    metadata = {
        "contract": V4_CONTRACT if is_v4 else cfg["contract"],
        "config_sha256": config_digest(cfg),
        "policy_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "inputs": input_size, "outputs": output_size,
    }
    if history_frames > 1:
        metadata.update(history_frames=history_frames, history_order="newest_to_oldest",
                        history_initialization="repeat_first_frame")
    if is_v4:
        metadata.update(
            blind=bool(actor.blind),
            scan_encoder=actor.scan_encoder_type,
            latent_dim=int(actor.latent_dim),
            grid_shape=list(GRID_SHAPE),
            grid_ordering=GRID_ORDERING,
            grid_resolution=0.1,
            grid_size=[1.6, 1.0],
            height_offset=0.4,
            height_clip=[-1.0, 1.0],
        )
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copyfile(config_path, args.output.with_suffix(".yaml"))
    print(f"Exported and compared PyTorch/ONNX outputs: {args.output}")


if __name__ == "__main__":
    main()
