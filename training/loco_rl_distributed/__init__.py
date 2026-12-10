"""Synchronous distributed AS2W PPO; network/storage definitions reuse loco_rl.

The feedforward, non-normalized AS2W baseline is supported. Each process owns
an equal-sized rollout buffer; gradients are averaged before gradient clipping.
Initialize torch.distributed before constructing the runner.
"""
