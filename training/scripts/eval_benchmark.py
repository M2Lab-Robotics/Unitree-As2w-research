"""Single-terrain benchmark. Run one named terrain at a time for paired trials."""
import math

import torch


def configure(cfg, args):
    gen = cfg.scene.terrain.terrain_generator
    tile = gen.sub_terrains[args.terrain]
    tile.proportion = 1.0
    gen.sub_terrains = {args.terrain: tile}
    gen.num_cols = args.num_envs
    gen.seed = args.seed
    cfg.events.reset_base.params["pose_range"]["yaw"] = (0., 0.)
    if "stairs" in args.terrain:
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
        self.wheels = sim.scene["robot"].find_bodies(sim.cfg.wheel_joint_names)[0]
        if len(self.wheels) != 4:
            raise ValueError("Expected four wheel bodies")
        self.hold = torch.zeros(sim.num_envs, device=sim.device, dtype=torch.long)
        self.success = torch.zeros_like(self.hold, dtype=torch.bool)
        self.arrival = torch.zeros_like(self.hold, dtype=torch.float)

    def update(self, active, oob, step):
        self.end[active] = self.robot.root_pos_w[active, :2]
        if not self.stairs:
            return
        xy = torch.cat((self.robot.root_pos_w[:, None, :2],
                        self.robot.body_pos_w[:, self.wheels, :2]), dim=1)
        xy = xy - self.sim.scene.env_origins[:, None, :2]
        outside = (xy[..., 1].abs() > 1.).any(1) | (xy[..., 0] < -1.).any(1) | (xy[..., 0] > self.edge).any(1)
        oob |= active & outside
        active &= ~outside
        reached = active & (xy[..., 0] >= self.line).all(1)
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
                          timeout=int((~(self.success | fell | oob)).sum()),
                          success_by_env=self.success.tolist(),
                          mean_crossing_s=self.arrival[self.success].mean().item() if self.success.any() else None)
        return result


if __name__ == "__main__":
    import eval_allterrain
    eval_allterrain.main(benchmark=True)
