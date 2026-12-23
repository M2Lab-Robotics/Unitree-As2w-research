"""Rollout diagnostics. Contact events are wheel touchdown transitions."""
import torch
from loco_rl.distributed import aggregate_pairs


@torch.no_grad()
def diagnostics(alg, sim, distributed, steps):
    buf, net = alg.storage, alg.actor_critic
    history, critic = buf.observations, buf.privileged_observations
    zt = net.teacher_code(critic)
    zs = net.student_encoder(history)
    x = history[..., :57]
    diff = net.actor(torch.cat((x, zt), -1)) - net.actor(torch.cat((x, zs), -1))
    action = diff.square().mean(-1)
    contact = critic[..., -8:-4] > 0.5
    touchdown = (contact[1:] & ~contact[:-1]).any(-1) & ~buf.dones[:-1, :, 0].bool()
    # Use a bounded subsample for the covariance spectrum, then average rank estimates.
    sample = zs.flatten(0, 1)[:4096]
    centered = sample - sample.mean(0)
    sigma = torch.linalg.eigvalsh(centered.T @ centered).clamp_min(0).sqrt()
    prob = sigma / sigma.sum().clamp_min(1e-12)
    effective_rank = (-torch.special.xlogy(prob, prob).sum()).exp() * (sigma.sum() > 0)
    one = x.new_ones(())
    pairs = {}

    def masked(key, values, mask):
        pairs[key] = ((values * mask).sum(), mask.sum())

    for key, value in {
        "latent_std_teacher": zt.flatten(0, 1).std(0).mean(),
        "latent_std_student": zs.flatten(0, 1).std(0).mean(),
        "latent_cosine_similarity": torch.nn.functional.cosine_similarity(zt, zs, dim=-1).mean(),
        "latent_mse": (zt - zs).square().mean(),
        "latent_effective_rank": effective_rank,
        "action_mse_teacher_vs_student": action.mean(),
    }.items():
        pairs["CTS/" + key] = (value, one)
    masked("CTS/action_mse_pre_contact", action[:-1], touchdown)
    masked("CTS/action_mse_in_contact", action[1:], touchdown)

    terrain = sim.scene.terrain
    curriculum = sim.curriculum_manager.cfg.terrain_levels.func
    cmd = sim.command_manager.get_term("base_velocity")
    advantage = (buf.returns - buf.values).squeeze(-1)
    for i, (name, group) in enumerate((("Teacher/", buf.teacher_mask), ("Student/", ~buf.teacher_mask))):
        count, clipped, kl = alg.role_stats[i]
        pairs[name + "clip_fraction"] = (clipped, count)
        if alg.schedule == "adaptive" and alg.desired_kl is not None:
            pairs[name + "kl"] = (kl, count)
        masked(name + "adv_mean", advantage, group.expand_as(advantage))
        masked(name + "adv_second", advantage.square(), group.expand_as(advantage))
        masked(name + "tracking", curriculum.last_tracking, group & curriculum.has_episode)
        masked(name + "complex_level", terrain.terrain_levels.float(), group & ~cmd.flat_envs)
        for i, kind in enumerate(curriculum.sub_terrain_names):
            masked(name + "level/" + kind, terrain.terrain_levels.float(), group & (curriculum.terrain_kind == i))
        pairs[name + "fall_rate"] = ((alg.failures * group).sum(), (buf.dones[..., 0] * group).sum())
        pairs[name + "total_env_steps"] = (group.sum().double() * steps, one * group.numel())
        masked(name + "latent_mse", (zt - zs).square().mean(-1), group.expand_as(action))
    result = aggregate_pairs(pairs, distributed)
    for name in ("Teacher/", "Student/"):
        if name + "adv_mean" in result:
            variance = result.pop(name + "adv_second") - result[name + "adv_mean"] ** 2
            result[name + "adv_std"] = max(0, variance) ** 0.5
    return result
