"""Process setup, collective updates and metric aggregation for multi-GPU PPO."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist


def initialize():
    """Initialize one NCCL worker per GPU using torchrun environment variables."""
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        raise ValueError("--distributed requires torchrun with at least two workers")
    if dist.is_initialized():
        raise RuntimeError("Process group already initialized")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=5))
    return dist.get_rank(), dist.get_world_size(), f"cuda:{local_rank}"


def require_initialized():
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before enabling distributed PPO")


def broadcast_module(module):
    with torch.no_grad():
        for value in module.state_dict().values():
            dist.broadcast(value, src=0)


def global_standardize(values):
    """Normalize by global sample mean/std, retaining baseline's unbiased std."""
    # compute_returns is called inside inference_mode by the original runner.
    # Collectives need ordinary tensors, including on their background streams.
    with torch.inference_mode(False), torch.no_grad():
        data = values.detach().clone().double()
        moments = torch.stack((data.sum(), data.square().sum(), data.new_tensor(data.numel())))
        dist.all_reduce(moments)
        mean = moments[0] / moments[2]
        variance = ((moments[1] - moments[0] * mean) / (moments[2] - 1).clamp_min(1)).clamp_min(0)
        return ((data - mean) / (variance.sqrt() + 1e-8)).to(values.dtype)


def average_gradients(module):
    """Average the complete gradient vector before applying gradient clipping."""
    params = [p for p in (module.parameters() if isinstance(module, torch.nn.Module) else module) if p.requires_grad]
    gradients = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
    gradients.div_(dist.get_world_size())
    dist.all_reduce(gradients)
    if not torch.isfinite(gradients).all():
        raise FloatingPointError("Non-finite PPO gradients on at least one rank; update aborted on all ranks")
    offset = 0
    for param in params:
        grad = gradients[offset:offset + param.numel()].view_as(param)
        if param.grad is None:
            param.grad = grad.clone()
        else:
            param.grad.copy_(grad)
        offset += param.numel()


def assert_synchronized(module):
    """Fail collectively if parameters diverged; called before the final save."""
    vector = torch.cat([p.detach().reshape(-1) for p in module.parameters()])
    reference = vector.clone()
    dist.broadcast(reference, src=0)
    error = (vector - reference).abs().max()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    if not torch.isfinite(error) or error.item() != 0:
        raise RuntimeError(f"Distributed policy parameters diverged: max difference {error.item()}")


def validate_rollout_settings(num_envs, train_cfg, log_dir):
    """Check that every worker will run the same number of PPO collectives."""
    require_initialized()
    if train_cfg.get("empirical_normalization", False):
        raise ValueError("Distributed AS2W baseline requires empirical_normalization=False")
    if train_cfg.get("logger", "tensorboard") != "tensorboard":
        raise ValueError("Distributed runner currently supports TensorBoard logging only")
    algorithm = train_cfg["algorithm"]
    spec = (
        num_envs, train_cfg["num_steps_per_env"], algorithm["num_mini_batches"],
        algorithm["num_learning_epochs"], algorithm.get("normalize_advantage_per_mini_batch", False),
        train_cfg.get("max_iterations"), log_dir, train_cfg.get("v31_warmup"),
        algorithm.get("cts_mirror_coef"), algorithm.get("cts_mirror_distill"),
    )
    specs = [None] * dist.get_world_size()
    dist.all_gather_object(specs, spec)
    if any(other != spec for other in specs):
        raise ValueError("All ranks require identical rollout, update, and log configurations")
    if num_envs * train_cfg["num_steps_per_env"] % algorithm["num_mini_batches"]:
        raise ValueError("Local rollout size must be divisible by num_mini_batches")


def gather_training_metrics(locs):
    """Merge training statistics on rank zero and keep the longest worker timings."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    episode = {}
    snapshots = {}
    for info in locs["ep_infos"]:
        for key, value in info.items():
            if key.startswith(("Curriculum/lane/up_", "Curriculum/lane/down_")) or (
                key.startswith("Curriculum/lane/") and key.count("/") == 3
            ):
                snapshots[key] = value
                continue
            tensor = torch.as_tensor(value).detach().double()
            total, count = episode.get(key, (0.0, 0))
            episode[key] = (total + tensor.sum().item(), count + tensor.numel())
    loss_keys = ("mean_value_loss", "mean_surrogate_loss", "mean_entropy", "mean_value")
    if locs["mean_velocity_loss"] is not None:
        loss_keys += ("mean_velocity_loss",)
    if locs.get("mean_swap_loss") is not None:
        loss_keys += ("mean_swap_loss",)
    report = {key: locs[key] for key in loss_keys}
    report["snapshots"] = {key: float(v) for key, v in snapshots.items()}
    report.update(episode=episode, rewards=list(locs["rewbuffer"]), lengths=list(locs["lenbuffer"]),
                  collection_time=locs["collection_time"], learn_time=locs["learn_time"])
    reports = [None] * world_size if rank == 0 else None
    dist.gather_object(report, reports, dst=0)
    if rank != 0:
        return None
    merged = dict(locs)
    for key in loss_keys:
        merged[key] = sum(r[key] for r in reports) / world_size
    for key in ("collection_time", "learn_time"):
        merged[key] = max(r[key] for r in reports)
    merged["rewbuffer"] = [v for r in reports for v in r["rewards"]]
    merged["lenbuffer"] = [v for r in reports for v in r["lengths"]]
    keys = {key for r in reports for key in r["episode"]}
    metrics = {}
    for key in keys:
        sums_counts = [r["episode"].get(key, (0.0, 0)) for r in reports]
        count = sum(pair[1] for pair in sums_counts)
        if count:
            metrics[key] = sum(pair[0] for pair in sums_counts) / count
    # Per-terrain stability metrics are cumulative means over completed routes.
    terrain_keys = {k for r in reports for k in r["snapshots"] if k.endswith("/attempts")}
    for key in terrain_keys:
        prefix = key.removesuffix("attempts")
        samples = [r["snapshots"] for r in reports if key in r["snapshots"]]
        metrics[key] = sum(row[key] for row in samples)
        for field in samples[0]:
            if field.startswith(prefix) and field != key:
                metrics[field] = sum(row[field] * row[key] for row in samples) / max(1, metrics[key])
    # Cumulative rates need the latest denominator on each rank, not a mean of ratios.
    for direction in ("up", "down"):
        prefix = f"Curriculum/lane/{direction}_"
        keys = {k for r in reports for k in r["snapshots"] if k.startswith(prefix) and k.endswith("_attempts")}
        attempts = passed = 0
        for k in keys:
            rate = k.removesuffix("_attempts")
            n = sum(r["snapshots"].get(k, 0) for r in reports)
            hits = sum(round(r["snapshots"].get(k, 0) * r["snapshots"].get(rate, 0)) for r in reports)
            metrics[k], metrics[rate] = n, hits / max(1, n)
            attempts += n
            passed += hits
        if keys:
            metrics[prefix + "pass"] = passed / max(1, attempts)
    merged["ep_infos"] = [metrics] if metrics else []
    return merged


def aggregate_pairs(pairs, distributed):
    """Reduce sums and sample counts together, including empty local strata."""
    values = torch.stack([torch.stack(pair) for pair in pairs.values()]).double()
    if distributed:
        dist.all_reduce(values)
    return {key: total / count for key, (total, count) in zip(pairs, values.tolist()) if count}
