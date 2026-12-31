"""Simulator adapter inputs. All default dimensions below are deliberately synthetic."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Geometry:
    pr: (
        torch.Tensor
    )  # [9,4], hip xyz, lateral offset, upper-leg z, mount pitch, foot x/z, radius
    q0: torch.Tensor
    scale: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    span: torch.Tensor  # static PD headroom in radians

    @classmethod
    def synthetic(cls):
        f = torch.tensor
        pr = f(
            [
                [0.3, 0.3, -0.3, -0.3],
                [0.1, -0.1, 0.1, -0.1],
                [0.0] * 4,
                [0.08, -0.08, 0.08, -0.08],
                [-0.21] * 4,
                [0.0] * 4,
                [0.0] * 4,
                [-0.22] * 4,
                [0.025] * 4,
            ]
        )
        return cls(
            pr,
            f([0.0, 0.6, -1.2] * 4),
            f([0.2, 0.4, 0.4] * 4),
            f([-1.0, -1.0, -2.5] * 4),
            f([1.0, 1.6, 0.0] * 4),
            torch.ones(12) * 0.45,
        )


def reach(q, g, pr, mod=np):
    bx, by, bz, l, d, ang, tx, tz, r = pr
    x, y, z = q[..., 0::3], q[..., 1::3], q[..., 2::3]
    z = y + z + ang
    s = mod.sin(x)
    c = mod.cos(x)
    u = d * mod.sin(y) + tx * mod.cos(z) + tz * mod.sin(z)
    v = d * mod.cos(y) - tx * mod.sin(z) + tz * mod.cos(z)
    return (
        (bx + u) * g[..., 0:1]
        + (by + l * c - v * s) * g[..., 1:2]
        + (bz + l * s + v * c) * g[..., 2:3]
        + r
    )
