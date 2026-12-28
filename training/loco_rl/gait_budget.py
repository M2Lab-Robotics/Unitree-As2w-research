"""Iteration-boundary decisions for the single V3 fine-tune."""

import math
import signal
import time
from pathlib import Path

import torch
import torch.distributed as dist


def ramp(it):
    return max(0.05, min(1.0, (it - 14999) / 20))


class Budget:
    def __init__(self, directory, started, device):
        self.directory = Path(directory)
        self.deadline = started + 295 * 60
        self.device = device
        self.signal = False
        self.start_iteration = None

    def request_stop(self, *_):
        self.signal = True

    def install(self):
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.request_stop)

    def decision(self, it, duration, losses, distributed):
        if self.start_iteration is None:
            self.start_iteration = it
        rank = dist.get_rank() if distributed else 0
        flags = torch.tensor(
            [int(self.signal), int(not all(map(math.isfinite, losses)))],
            device=self.device,
            dtype=torch.int32,
        )
        if distributed:
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        reason = 0
        if rank == 0:
            if flags[1]:
                reason = 1
            elif flags[0] or (self.directory / "STOP").exists():
                reason = 2
            elif time.monotonic() + duration >= self.deadline:
                reason = 3
            elif (
                not isinstance(self, V31Budget) and self.start_iteration <= 17000
                and it >= 17250
                and not (self.directory / "decision_17000.json").exists()
            ):
                reason = 4
        result = torch.tensor(reason, device=self.device)
        if distributed:
            dist.broadcast(result, src=0)
        return ("", "nonfinite", "STOP", "wall_clock", "missing_evaluation")[result.item()]


class V31Budget(Budget):
    def __init__(self, directory, started, device, warmup=1000):
        super().__init__(directory, started, device)
        self.deadline = started + 1425 * 60
        self.warmup = warmup

    def increment(self, it):
        return 1.0 if self.warmup <= 0 else min(1.0, (it+1)/self.warmup)

    @staticmethod
    def remaining(start, requested):
        if not 0 <= start <= 15000:
            raise ValueError("Outside V3.1 budget")
        return min(requested, 15000-start)


class V4Budget(V31Budget):
    """Perceptive CTS V4.0a budget: single-run 23h45m soft limit, 1000-iter ramp."""

    def __init__(self, directory, started, device, warmup=1000, target_iterations=15000):
        super().__init__(directory, started, device, warmup=warmup)
        self.target_iterations = int(target_iterations)

    def remaining(self, start, requested):
        if not 0 <= start <= self.target_iterations:
            raise ValueError("Outside V4 budget")
        return min(requested, self.target_iterations - start)
