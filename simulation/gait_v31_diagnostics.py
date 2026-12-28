"""Read-only diagnostics for the exported 6-frame Student."""

import math

import numpy as np

PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14]
SIGN = np.array([-1, 1, 1] * 4 + [1] * 4, np.float32)


def mirror_history(h):
    reflected = h.copy()
    reflected[:, [0, 2, 4, 7, 8]] *= -1
    for i in (9, 25, 41):
        reflected[:, i : i + 16] = h[:, i : i + 16][:, PERM] * SIGN
    return reflected


class Diagnostics:
    def __init__(self, runtime):
        self.rt = runtime
        self.samples = []
        self.errors = []
        self.joints = None

    def infer(self, h):
        return self.rt.session.run(None, {self.rt.input_name: h.reshape(1, 342)})[0][0]

    def sample(self, model, data, base):
        if self.joints is None:
            self.joints = [model.joint(n).dofadr[0] for n in self.rt.config["joint_names"][:12]]
        yaw = math.degrees(math.atan2(data.xmat[base, 3], data.xmat[base, 0]))
        self.samples.append((abs(yaw), abs(data.xpos[base, 1]), np.mean(data.qvel[self.joints] ** 2)))
        if (len(self.samples) - 1) % 10 == 0:
            other = self.infer(mirror_history(self.rt.history))
            self.errors.append(np.mean((other - self.rt.previous_action[PERM] * SIGN) ** 2))

    def report(self, trial, name):
        a = np.asarray(self.samples)
        h = np.zeros((6, 57), np.float32)
        h[:, 5] = -1
        h[:, 6] = 0.6 * self.rt.config["commands_scale"][0]
        u = self.infer(h)
        result = {
            "mirror_rms": float(np.sqrt(np.mean(self.errors))),
            "policy_lr_asym": [
                float(abs(v))
                for v in (
                    u[0] + u[3],
                    u[6] + u[9],
                    u[2] - u[5],
                    u[8] - u[11],
                    (u[12] + u[14] - u[13] - u[15]) / 2,
                )
            ],
        }
        if trial.h:
            for i, key in enumerate(("abs_yaw_deg", "abs_y_m")):
                result["peak_" + key] = a[:, i].max()
                result["final_" + key] = a[-1, i]
                result["pass2_" + key] = a[round(trial.two / 0.02) - 1, i] if trial.two is not None else None
            for offset in (0, 25):
                part = (
                    []
                    if trial.hit is None
                    else trial.trace.samples[trial.hit + offset : trial.hit + offset + 25]
                )
                result[f"pitch_peak_{offset}"] = max((abs(row[15]) for row in part), default=None)
        else:
            start = {"stand": 2, "push": 5}.get(name, 4) * 50 - 1
            result["leg_rms"] = np.sqrt(a[start:, 2].mean())
        return result
