"""Collectives shared by distributed PPO and its runner."""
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
        raise RuntimeError("Initialize torch.distributed before using loco_rl_distributed")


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
    params = [p for p in module.parameters() if p.requires_grad]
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
