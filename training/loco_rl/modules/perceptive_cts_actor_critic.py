"""Perceptive concurrent teacher/student policy for the AS2W 716-dim contract."""

from __future__ import annotations

import torch
from torch import nn

from loco_rl.modules.actor_critic import ActorCritic, build_mlp
from loco_rl.modules.cts_actor_critic import L2Norm
from loco_rl.utils import resolve_nn_activation

PROPRIO_DIM = 342
FRAME_DIM = 57
SCAN_DIM = 187
HEIGHT_START = PROPRIO_DIM
HEIGHT_END = PROPRIO_DIM + SCAN_DIM
VALID_START = HEIGHT_END
VALID_END = VALID_START + SCAN_DIM
OBS_DIM = VALID_END
CRITIC_DIM = 255
ACTION_DIM = 16
LATENT_DIM = 64
GRID_SHAPE = (11, 17)
V4_CONTRACT = "as2w-perceptive-716-v1"
GRID_ORDERING = "xy"


class ScanCNN(nn.Module):
    """Lightweight 3-layer CNN over [B, 2, 11, 17] (height, valid). Total: 44,976 params."""

    def __init__(self, out_dim: int = 64, activation: str = "elu"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1),
            resolve_nn_activation(activation),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            resolve_nn_activation(activation),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            resolve_nn_activation(activation),
        )
        self.proj = nn.Sequential(
            nn.Linear(32 * 3 * 5, out_dim),
            resolve_nn_activation(activation),
        )

    def forward(self, scan_chw: torch.Tensor) -> torch.Tensor:
        features = self.conv(scan_chw).flatten(1)
        return self.proj(features)


class ScanMLP(nn.Module):
    """Optional MLP ablation encoder over flattened [B, 374] (height, valid)."""

    def __init__(self, out_dim: int = 64, activation: str = "elu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(SCAN_DIM * 2, 128),
            resolve_nn_activation(activation),
            nn.Linear(128, out_dim),
            resolve_nn_activation(activation),
        )

    def forward(self, scan_flat: torch.Tensor) -> torch.Tensor:
        return self.net(scan_flat)


def _make_norm(latent_norm: str, dim: int) -> nn.Module | None:
    if latent_norm == "l2":
        return L2Norm()
    if latent_norm == "layernorm":
        return nn.LayerNorm(dim)
    if latent_norm == "none":
        return None
    raise ValueError(f"Unknown CTS latent normalization: {latent_norm!r}")


class PerceptiveStudentEncoder(nn.Module):
    """Single callable container for all Student submodules (proprio + scan + fusion)."""

    def __init__(
        self,
        *,
        activation: str = "elu",
        latent_norm: str = "l2",
        latent_dim: int = LATENT_DIM,
        scan_encoder_type: str = "cnn",
        blind: bool = False,
    ):
        super().__init__()
        if scan_encoder_type not in ("cnn", "mlp"):
            raise ValueError(f"Unsupported scan_encoder_type: {scan_encoder_type!r}")
        self.scan_encoder_type = scan_encoder_type
        self.blind = bool(blind)
        self.latent_dim = int(latent_dim)

        self.proprio_encoder = nn.Sequential(
            build_mlp(PROPRIO_DIM, (256, 128), 64, activation),
            resolve_nn_activation(activation),
        )
        if scan_encoder_type == "cnn":
            self.scan_encoder = ScanCNN(64, activation)
        else:
            self.scan_encoder = ScanMLP(64, activation)

        fusion = nn.Sequential(
            nn.Linear(128, 128),
            resolve_nn_activation(activation),
            nn.Linear(128, self.latent_dim),
        )
        norm = _make_norm(latent_norm, self.latent_dim)
        if norm is not None:
            fusion.append(norm)
        self.fusion_head = fusion

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != OBS_DIM:
            raise ValueError(f"Expected last dim {OBS_DIM}, got {obs.shape[-1]}")
        lead = obs.shape[:-1]
        flat = obs.reshape(-1, OBS_DIM)
        e_prop = self.proprio_encoder(flat[:, :PROPRIO_DIM])
        if self.blind:
            masked_scan = torch.zeros_like(e_prop)
        else:
            scan_flat = flat[:, HEIGHT_START:VALID_END]
            valid = flat[:, VALID_START:VALID_END]
            has_valid = (valid.sum(dim=-1, keepdim=True) > 0).to(flat.dtype)
            if self.scan_encoder_type == "cnn":
                scan_in = scan_flat.view(-1, 2, *GRID_SHAPE)
            else:
                scan_in = scan_flat
            e_scan = self.scan_encoder(scan_in)
            # Zero out after the last biased layer so all-invalid maps have zero residue.
            masked_scan = has_valid * e_scan
        latent = self.fusion_head(torch.cat((e_prop, masked_scan), dim=-1))
        return latent.reshape(*lead, self.latent_dim)


class PerceptiveCTSActorCritic(ActorCritic):
    """Perceptive CTS (V4.0a): 716-dim Student, 255-dim Critic, 64-dim latent, 121-dim Actor."""

    is_cts = True
    v4_contract = V4_CONTRACT
    grid_ordering = GRID_ORDERING
    grid_shape = GRID_SHAPE

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        *,
        activation: str = "elu",
        teacher_obs_mode: str = "privileged",
        latent_norm: str = "l2",
        distill_scope: str = "all",
        latent_dim: int = LATENT_DIM,
        scan_encoder_type: str = "cnn",
        blind: bool = False,
        **kwargs,
    ):
        if (num_actor_obs, num_critic_obs, num_actions) != (OBS_DIM, CRITIC_DIM, ACTION_DIM):
            raise ValueError(
                f"PerceptiveCTS requires ({OBS_DIM}, {CRITIC_DIM}, {ACTION_DIM}), "
                f"got ({num_actor_obs}, {num_critic_obs}, {num_actions})"
            )
        if teacher_obs_mode not in ("privileged", "full") or distill_scope not in ("all", "student_only"):
            raise ValueError("Invalid CTS observation mode or distillation scope")
        if latent_dim != LATENT_DIM:
            raise ValueError(f"PerceptiveCTS V4.0a requires latent_dim={LATENT_DIM}, got {latent_dim}")
        super().__init__(FRAME_DIM + latent_dim, CRITIC_DIM, ACTION_DIM, activation=activation, **kwargs)
        self.distill_scope = distill_scope
        self.teacher_start = FRAME_DIM if teacher_obs_mode == "privileged" else 0
        self.latent_norm = latent_norm
        self.latent_dim = int(latent_dim)
        self.scan_encoder_type = scan_encoder_type
        self.blind = bool(blind)

        self.teacher_encoder = build_mlp(CRITIC_DIM - self.teacher_start, (256, 128), latent_dim, activation)
        norm = _make_norm(latent_norm, latent_dim)
        if norm is not None:
            self.teacher_encoder.append(norm)

        self.student_encoder = PerceptiveStudentEncoder(
            activation=activation,
            latent_norm=latent_norm,
            latent_dim=latent_dim,
            scan_encoder_type=scan_encoder_type,
            blind=blind,
        )

    def estimator_modules(self) -> nn.Module:
        return self.student_encoder

    def teacher_code(self, critic: torch.Tensor) -> torch.Tensor:
        return self.teacher_encoder(critic[..., self.teacher_start:])

    def _actor_mean(self, observations) -> torch.Tensor:
        if isinstance(observations, tuple):
            obs, critic, mask = observations
            z = torch.where(
                mask[:, None],
                self.teacher_code(critic),
                self.student_encoder(obs).detach(),
            )
        else:
            obs = observations
            z = self.student_encoder(obs)
        return self.actor(torch.cat((obs[..., :FRAME_DIM], z), dim=-1))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.act_inference(observation)
