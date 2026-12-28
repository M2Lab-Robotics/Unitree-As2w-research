"""Left/right reflection for AS2W CTS. No simulator dependency."""

import torch


class Mirror:
    def __init__(self, rays, device):
        xy = rays.detach().cpu()[:, :2]
        if xy.shape != (187, 2):
            raise ValueError("Expected 187 scan rays")
        reflected = xy * xy.new_tensor([1, -1])
        distance = (reflected[:, None] - xy).abs().amax(-1)
        j = distance.argmin(1)
        if not torch.equal(j[j], torch.arange(187)) or not (xy[j] - reflected).abs().max() < 1e-6:
            raise ValueError("Invalid reflection of scanner")
        self.scan_perm = j.clone()
        p = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14]
        sign = [-1, 1, 1] * 4 + [1] * 4
        frame = list(range(9)) + [k + i for k in (9, 25, 41) for i in p]
        fs = [-1, 1, -1, 1, -1, 1, 1, -1, -1] + sign * 3
        critic = frame + [57, 58, 59] + (j + 60).tolist() + [248, 247, 250, 249, 252, 251, 254, 253]
        hist_idx = [57 * k + i for k in range(6) for i in frame]
        perceptive = hist_idx + (j + 342).tolist() + (j + 529).tolist()
        self.maps = {}
        for idx, signs in [
            (p, sign),
            (frame, fs),
            (critic, fs + [1, -1, 1] + [1] * 195),
            (hist_idx, fs * 6),
            (perceptive, fs * 6 + [1] * 374),
        ]:
            self.maps[len(idx)] = (
                torch.tensor(idx, device=device),
                torch.tensor(signs, device=device, dtype=torch.float32),
            )

    def __call__(self, x):
        idx, signs = self.maps[x.shape[-1]]
        return x.index_select(-1, idx) * signs
