"""Single-terrain benchmark. Run one named terrain at a time for paired trials."""
import math

import torch


def record_tile_exit(env, margin=0.5):
    """Keep terminal positions for direction classification before Isaac auto-reset."""
    from as2w_tasks.mdp.all_terrain import tile_out_of_bounds

    env.benchmark_terminal_xy = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return tile_out_of_bounds(env, margin)


def configure(cfg, args):
    gen = cfg.scene.terrain.terrain_generator
    tile = gen.sub_terrains[args.terrain]
    tile.proportion = 1.0
    gen.sub_terrains = {args.terrain: tile}
    gen.num_cols = args.num_envs
    gen.seed = args.seed
    cfg.events.reset_base.params["pose_range"]["yaw"] = (0., 0.)
    if "stairs" in args.terrain:
        if args.step_height is not None:
            tile.step_height_range = (args.step_height, args.step_height)
        if args.step_width is not None:
            tile.step_width = args.step_width
        cfg.terminations.terrain_out_of_bounds.func = record_tile_exit
        # Increase both borders by 2 m while preserving all stair dimensions.
        gen.size = tuple(side + 4.0 for side in gen.size)
        tile.border_width += 2.0
    elif args.terrain == "flat":
        # Allow an uninterrupted forward trial at 0.5 m/s.
        gen.size = (max(14., args.duration_s + 4.), 10.)


class Trial:
    def __init__(self, sim, args):
        self.sim = sim
        self.robot = sim.scene["robot"].data
        self.start = self.robot.root_pos_w[:, :2].clone()
        self.end = self.start.clone()
        self.stairs = "stairs" in args.terrain
        if not self.stairs:
            return
        gen = sim.scene.terrain.cfg.terrain_generator
        tile = gen.sub_terrains[args.terrain]
        self.line = gen.size[0] / 2 - tile.border_width
        self.edge = gen.size[0] / 2
        self.height = tile.step_height_range[0] + (args.level + .5) / 8 * (
            tile.step_height_range[1] - tile.step_height_range[0])
        self.wheels, self.wheel_names = sim.scene["robot"].find_bodies(sim.cfg.wheel_joint_names)
        if len(self.wheels) != 4:
            raise ValueError("Expected four wheel bodies")
        self.hold = torch.zeros(sim.num_envs, device=sim.device, dtype=torch.long)
        self.success = torch.zeros_like(self.hold, dtype=torch.bool)
        self.arrival = torch.zeros_like(self.hold, dtype=torch.float)
        self.oob_lateral = torch.zeros_like(self.success)
        self.oob_back = torch.zeros_like(self.success)
        self.oob_overshoot = torch.zeros_like(self.success)
        self.crossed = torch.zeros_like(self.success)

    def classify_exit(self, xy, candidates, *, tile_exit=False):
        # A corner exit counts once, prioritising lateral boundary violations.
        lateral = candidates & (xy[..., 1].abs() > 1.).any(1)
        back = candidates & ~lateral & (xy[..., 0] < -1.).any(1)
        forward = candidates & ~lateral & ~back
        if not tile_exit:
            forward &= (xy[..., 0] > self.edge).any(1)
        self.oob_lateral |= lateral
        self.oob_back |= back
        self.oob_overshoot |= forward
        return lateral | back | forward

    def update(self, active, oob, step):
        self.end[active] = self.robot.root_pos_w[active, :2]
        if not self.stairs:
            return
        xy = torch.cat((self.robot.root_pos_w[:, None, :2],
                        self.robot.body_pos_w[:, self.wheels, :2]), dim=1)
        xy = xy - self.sim.scene.env_origins[:, None, :2]
        if hasattr(self.sim, "benchmark_terminal_xy"):
            classified = self.oob_lateral | self.oob_back | self.oob_overshoot
            self.classify_exit(self.sim.benchmark_terminal_xy[:, None], oob & ~classified, tile_exit=True)
        outside = self.classify_exit(xy, active)
        oob |= outside
        active &= ~outside
        reached = active & (xy[..., 0] >= self.line).all(1)
        self.crossed |= reached
        self.hold = torch.where(reached, self.hold + 1, 0)
        self.arrival[self.hold == 1] = step * self.sim.step_dt
        self.success |= self.hold > math.ceil(1. / self.sim.step_dt)
        active &= ~self.success

    def report(self, fell, oob):
        result = {"mean_displacement_m": (self.end - self.start).norm(dim=-1).mean().item()}
        if self.stairs:
            result.update(step_height_m=self.height, finish_x_m=self.line,
                          success=int(self.success.sum()), success_rate=self.success.float().mean().item(),
                          falls=int(fell.sum()), out_of_bounds=int(oob.sum()),
                          oob_lateral=int(self.oob_lateral.sum()), oob_back=int(self.oob_back.sum()),
                          oob_overshoot=int(self.oob_overshoot.sum()), crossed=int(self.crossed.sum()),
                          timeout=int((~(self.success | fell | oob)).sum()),
                          success_by_env=self.success.tolist(),
                          mean_crossing_s=self.arrival[self.success].mean().item() if self.success.any() else None)
        return result


class Diagnostics:
    """Per-episode samples. Exclude auto-reset states and the hold after crossing."""

    def __init__(self, sim, args, mode, trial):
        self.sim, self.trial = sim, trial
        self.robot = sim.scene["robot"]
        self.data = self.robot.data
        self.dt = sim.step_dt
        self.stationary = mode in ("standing", "stop")
        self.stop_tick = math.ceil(args.stop_at / self.dt) if mode == "stop" else 0
        self.push_tick = None if args.push_at is None else math.ceil(args.push_at / self.dt)
        self.valid = torch.zeros((math.ceil(args.duration_s / self.dt), sim.num_envs),
                                 device=sim.device, dtype=torch.bool)
        self.vx = torch.zeros_like(self.valid, dtype=torch.float)
        self.pitch_rate = torch.zeros_like(self.vx)
        if trial.stairs:
            gen = sim.scene.terrain.cfg.terrain_generator
            tile = gen.sub_terrains[args.terrain]
            self.tread = tile.step_width
            # Match the centre platform actually generated by Isaac's pyramid mesh.
            count = int((min(gen.size) - 2 * tile.border_width - tile.platform_width) // (2 * self.tread)) + 1
            self.riser = trial.line - count * self.tread
            self.first_contact = torch.zeros_like(trial.hold)
            self.sensor = sim.scene["robot_contact_sensor"]
            self.contacts = self.sensor.find_bodies(trial.wheel_names, preserve_order=True)[0]
        if self.stationary:
            self.hips = self.robot.find_joints(".*_hip")[0]
            self.wheels = self.robot.find_bodies(sim.cfg.wheel_joint_names, preserve_order=True)[0]
            self.xy = self.vx.new_zeros((*self.vx.shape, 2))
            self.width = torch.zeros_like(self.xy)
            self.centre_width = torch.zeros_like(self.xy)
            # as2w_sim.urdf wheel collision centres in FR/FL/RR/RL foot frames.
            self.offset = self.vx.new_tensor([-.0546, .0546, -.0546, .0546])
            self.base_z = torch.zeros_like(self.vx)
            self.tilt = torch.zeros_like(self.vx)
            self.hip_mse = torch.zeros_like(self.vx)

    def push(self, active):
        ids = active.nonzero(as_tuple=True)[0]
        velocity = self.data.root_vel_w[ids].clone()
        velocity[:, 1] += .3
        self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)

    def record(self, active, tick, commands):
        self.valid[tick] = active
        self.vx[tick] = self.data.root_lin_vel_b[:, 0]
        self.pitch_rate[tick] = self.data.root_ang_vel_b[:, 1].abs()
        if self.trial.stairs:
            self.valid[tick] &= commands[:, 0] > 0
            # First loaded wheel near the forward riser. Contact sensors provide
            # net body forces, not the identity of the contacted mesh face.
            wheels = self.data.body_pos_w[:, self.trial.wheels, 0] - self.sim.scene.env_origins[:, 0:1]
            forces = self.sensor.data.net_forces_w[:, self.contacts].norm(dim=-1)
            touched = ((wheels >= self.riser - .086) & (forces > 1.)).any(1)
            self.first_contact[(self.first_contact == 0) & active & touched] = tick + 1
        if self.stationary:
            self.xy[tick] = self.data.root_pos_w[:, :2]
            self.base_z[tick] = self.data.root_pos_w[:, 2] - self.sim.scene.env_origins[:, 2]
            self.tilt[tick] = torch.rad2deg(torch.acos((-self.data.projected_gravity_b[:, 2]).clamp(-1., 1.)))
            feet = self.data.body_pos_w[:, self.wheels]
            self.width[tick] = (feet[:, ::2] - feet[:, 1::2]).norm(dim=-1)
            # Second rotation column, i.e. each foot's local Y axis in world coordinates.
            w, x, y, z = self.data.body_quat_w[:, self.wheels].unbind(dim=-1)
            axis = torch.stack((2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)), dim=-1)
            centres = feet + axis * self.offset[:, None]
            self.centre_width[tick] = (centres[:, ::2] - centres[:, 1::2]).norm(dim=-1)
            q = self.data.joint_pos[:, self.hips] - self.data.default_joint_pos[:, self.hips]
            self.hip_mse[tick] = q.square().mean(1)

    def window(self, start, end):
        # Only completed windows count. Include denominator to expose censoring.
        if start >= end or end > self.valid.shape[0]:
            return None
        mask = self.valid[end - 1]
        if not mask.any():
            return {"envs": 0}
        origin = self.xy[start - 1] if start else self.trial.start
        displacement = (self.xy[end - 1, mask] - origin[mask]).norm(dim=-1)
        width = self.width[start:end, mask]
        spread = width.amax(0) - width.amin(0)
        track = self.centre_width[start:end, mask]
        track_range = track.amax(0) - track.amin(0)
        return {
            "envs": int(mask.sum()), "duration_s": (end - start) * self.dt,
            "mean_net_drift_m": displacement.mean().item(),
            "p95_net_drift_m": torch.quantile(displacement, .95).item(),
            "mean_foot_origin_width_front_rear_m": width.mean((0, 1)).tolist(),
            "p95_foot_origin_width_range_front_rear_m": torch.quantile(spread, .95, dim=0).tolist(),
            "mean_wheel_centre_width_front_rear_m": track.mean((0, 1)).tolist(),
            "p95_wheel_centre_width_range_front_rear_m": torch.quantile(track_range, .95, dim=0).tolist(),
            "mean_base_z_m": self.base_z[start:end, mask].mean().item(),
            "hip_rms_rad": self.hip_mse[start:end, mask].mean().sqrt().item(),
            "max_tilt_deg": self.tilt[start:end, mask].max().item(),
        }

    def report(self):
        count = self.valid.sum(0)
        mean = (self.vx * self.valid).sum(0) / count.clamp_min(1)
        variance = ((self.vx - mean).square() * self.valid).sum(0) / count.clamp_min(1)
        pitch = self.pitch_rate[self.valid]
        result = {
            "mean_vx_std_m_s": variance[count >= 2].sqrt().mean().item() if (count >= 2).any() else None,
            "p95_abs_pitch_rate_rad_s": torch.quantile(pitch, .95).item() if pitch.numel() else None,
        }
        if self.trial.stairs:
            hit = self.first_contact[self.first_contact > 0]
            result.update(step_width_m=self.tread, first_riser_x_m=self.riser,
                          first_contact_envs=hit.numel(),
                          mean_first_contact_proxy_s=hit.float().mean().item() * self.dt if hit.numel() else None)
        if self.stationary:
            settle = math.ceil(2. / self.dt)
            end = self.valid.shape[0]
            start = self.stop_tick
            boundary = end if self.push_tick is None else self.push_tick
            result["stop_at_s"] = start * self.dt
            result["first_10s"] = self.window(start, start + math.ceil(10. / self.dt)) if (boundary - start) * self.dt >= 10 else None
            result["transient"] = self.window(start, min(start + settle, boundary))
            result["steady"] = self.window(start + settle, boundary)
            if self.push_tick is not None:
                result["push_at_s"] = self.push_tick * self.dt
                result["recovery"] = self.window(self.push_tick, self.push_tick + settle)
                result["post_recovery"] = self.window(self.push_tick + settle, end)
        return result


if __name__ == "__main__":
    import eval_allterrain
    eval_allterrain.main(benchmark=True)
