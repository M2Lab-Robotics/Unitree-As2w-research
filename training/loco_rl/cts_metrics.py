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
    has_step_v2 = hasattr(curriculum, "pop_window") and hasattr(cmd, "layout")
    if has_step_v2:
        win_totals, win_by_row = curriculum.pop_window()
        step_counts = sorted({int(c) for _, _, empty, c, _, _ in curriculum.v2_signature["tiles"]
                              if not empty and int(c) > 0})
        unit = one / torch.distributed.get_world_size() if distributed else one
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
        if has_step_v2:
            stairs = group & ~cmd.flat_envs
            _, height = cmd.layout.geometry(terrain.terrain_levels)
            masked(name + "step/height_cm", height * 100, stairs)
            totals = curriculum.totals
            # Cumulative counts track sample budget; rates use the latest window so curves stay live.
            pairs[name + "step/attempts"] = ((totals["attempts"] * stairs).sum(), unit)
            win_attempts = (win_totals["attempts"] * stairs).sum()
            for key, values in win_totals.items():
                if key != "attempts":
                    pairs[name + "step/" + key + "_per_attempt"] = ((values * stairs).sum(), win_attempts)
            pairs[name + "step/contact_count"] = ((totals["contacts"] * stairs).sum(), unit)
            pairs[name + "fall_rate"] = ((win_totals["fell"] * group).sum(), (win_totals["attempts"] * group).sum())
            for n in step_counts:
                mask = group & (cmd.layout.count == n)
                by_row = (curriculum.by_row * mask[:, None, None]).sum(0)
                w_row = (win_by_row * mask[:, None, None]).sum(0)
                for row, h in enumerate(curriculum.v2_signature["heights"]):
                    prefix = f"{name}step/{n}x{round(100*h)}cm/"
                    pairs[prefix + "attempts"] = (by_row[row, 0], unit)
                    pairs[prefix + "pass_rate"] = (w_row[row, 1], w_row[row, 0])
    if getattr(alg, "cts_mirror_coef", 0):
        for role, (leg, wheel, n) in zip(("Teacher", "Student"), alg.mirror_stats):
            pairs[role+"/mirror_leg"] = (leg, n)
            pairs[role+"/mirror_wheel"] = (wheel, n)
        leg, wheel, n = alg.mirror_stats.sum(0)
        pairs["Loss/symmetry"] = ((3*leg+wheel)/4, n)
    if hasattr(cmd, "window_stats"):
        s = cmd.window_stats
        unit = one / torch.distributed.get_world_size() if distributed else one
        pairs["Window/completed"] = (s[0], unit)
        for key, a, b in (("hit",1,0), ("exit",2,0), ("align_integral",3,0), ("blocked",5,4),
                          ("stall_after_hit",7,6), ("leg_saturation",9,8), ("leg_energy",10,8),
                          ("wet_high",12,11), ("wet_pass",13,12), ("wet_fall",14,12)):
            pairs["Window/"+key] = (s[a], s[b])
    if history.shape[-1] == 716:
        valid = history[..., 529:716]
        pairs["V4/map_valid_rate"] = (valid.sum(), valid.new_tensor(valid.numel()))
        env_all_valid = (valid.sum(-1) > 0).float()
        pairs["V4/map_has_valid_env_rate"] = (env_all_valid.sum(), env_all_valid.new_tensor(env_all_valid.numel()))
    if hasattr(cmd, "v4_window_stats"):
        vs = cmd.v4_window_stats
        unit = one / torch.distributed.get_world_size() if distributed else one
        for idx, tag in enumerate(("up_fwd", "up_rev")):
            base = idx * 4
            pairs[f"V4Window/{tag}_completed"] = (vs[base], unit)
            pairs[f"V4Window/{tag}_pass_rate"] = (vs[base + 1], vs[base])
            pairs[f"V4Window/{tag}_hit_rate"] = (vs[base + 2], vs[base])
            pairs[f"V4Window/{tag}_exit_rate"] = (vs[base + 3], vs[base])
    result = aggregate_pairs(pairs, distributed)
    if "Window/leg_energy" in result:
        result["Window/leg_rms"] = (result.pop("Window/leg_energy")/12)**.5
    for name in ("Teacher/", "Student/"):
        if name + "adv_mean" in result:
            variance = result.pop(name + "adv_second") - result[name + "adv_mean"] ** 2
            result[name + "adv_std"] = max(0, variance) ** 0.5
    return result
