"""Flat SR policy I/O, training and offline playback share identical preprocessing."""

import json
import math
from pathlib import Path

import torch
from torch import nn

from geometry import reach


def settings():
    return json.loads(Path(__file__).with_name("sr_config.json").read_text())


ACTOR = 420
# velocity, height, contact loads, motor current, instantaneous external force, friction,
# non-foot contact, remaining push, step phase during a pulse.
EXTRA = 3 + 1 + 4 + 12 + 3 + 1 + 1 + 1
CRITIC = ACTOR + EXTRA


def mlp(n, h, o, gain):
    seq = []
    for width in h:
        seq.extend([nn.Linear(n, width), nn.ELU()])
        nn.init.orthogonal_(seq[-2].weight, 1.4142)
        nn.init.zeros_(seq[-2].bias)
        n = width
    head = nn.Linear(n, o)
    nn.init.orthogonal_(head.weight, gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*seq, head)


class Actor(nn.Module):
    """420 raw inputs, 12 dimensionless residuals. First frame oldest."""

    def __init__(self, cfg):
        super().__init__()
        scl = [0.25] * 3 + [1.0] * 3 + [1.0] * 12 + [0.08] * 12 + [0.25, 0.5, 0.5] * 4
        self.register_buffer("obs_gain", torch.tensor(scl * 10))
        self.net = mlp(ACTOR, cfg["hidden"], 12, 0.035)

    def forward(self, obs):
        return 2.0 * torch.tanh(0.5 * self.net((obs * self.obs_gain).clamp(-5.0, 5.0)))


class Critic(nn.Module):
    def __init__(self, cfg, actor):
        super().__init__()
        self.register_buffer(
            "obs_gain",
            torch.cat([actor.obs_gain.detach().cpu().clone(), torch.ones(EXTRA)]),
        )
        self.net = mlp(CRITIC, cfg["hidden"], 1, 1.0)

    def forward(self, obs):
        return self.net((obs * self.obs_gain).clamp(-5.0, 5.0)).squeeze(-1)


class Recovery(Actor):
    def __init__(self, cfg, geometry):
        super().__init__(cfg)
        for k, v in [
            ("pr", geometry.pr),
            ("neutral", geometry.q0),
            ("prev_scale", geometry.scale),
            ("res", cfg["residual_rad"] * 4),
            ("lower", geometry.lower),
            ("upper", geometry.upper),
        ]:
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32).clone())
        self.register_buffer("pd_span", geometry.span / self.res)
        self.register_buffer("inside_lo", self.lower.clone())
        self.register_buffer("inside_hi", self.upper.clone())
        self.mem = 1.0 - cfg["step_fraction"]
        self.at = cfg["low_at"]
        self.taper = cfg["taper"]
        self.low = nn.Linear(*cfg["hidden"][:2])
        self.fast = nn.Linear(*cfg["hidden"][:2])
        for branch in (self.low, self.fast):
            nn.init.zeros_(branch.weight)
            nn.init.zeros_(branch.bias)

    def depth(self, obs):
        h = obs.reshape(-1, 10, 42)
        foot = reach(h[:, :, 6:18] + self.neutral, h[:, :, 3:6], self.pr, torch)
        return foot.amax(2).amin(1, True)

    def gate(self, obs):
        return ((self.at - self.depth(obs)) / self.taper).clamp(0.0, 1.0)

    def activity(self, obs, d):
        tilt = -obs[:, -37:-36]
        pose = (math.cos(math.radians(10)) - tilt) / (
            math.cos(math.radians(10)) - math.cos(math.radians(22))
        )
        speed = (
            torch.linalg.vector_norm(obs[:, -42:-40], dim=1, keepdim=True) - 0.55
        ) / 1.45
        return torch.maximum(pose, speed).clamp(0.0, 1.0) * ((d - 0.26) / 0.08).clamp(
            0.0, 1.0
        )

    def forward(self, obs):
        d = self.depth(obs)
        g = ((self.at - d) / self.taper).clamp(0.0, 1.0)
        f = self.activity(obs, d)
        h = self.net[1](self.net[0]((obs * self.obs_gain).clamp(-5.0, 5.0)))
        h = self.net[3](self.net[2](h) + g * self.low(h) + f * self.fast(h))
        raw = 2.0 * torch.tanh(0.5 * self.net[6](self.net[5](self.net[4](h))))
        cur = obs[:, -36:-24] + self.neutral
        last = obs[:, -12:] * self.prev_scale + self.neutral
        u = (cur + self.res * raw).clamp(self.lower, self.upper)
        inner = u + self.mem * (last - u)
        y = torch.where(
            g == 0.0, raw, ((u + g * (inner - u) - cur) / self.res).clamp(-2.0, 2.0)
        )
        return y + g * (y - y.clamp(-self.pd_span, self.pd_span)).neg()


def blend(ctrl, x, y):
    # Same recurrent coefficient as D0 on low poses. Only add the missing fraction at full height.
    d = ctrl.gate(x)
    cur = x[:, -36:-24] + ctrl.neutral
    old = x[:, -12:] * ctrl.prev_scale + ctrl.neutral
    high = cur + y * ctrl.res
    dest = high.clamp(ctrl.lower, ctrl.upper)
    # y has the D0 low-pass recurrence already. In transition keep the original mixture and
    # extend its high-stance contribution. At full height the actual proposed target, not an out of range action, is blended.
    zero = (dest + 0.2 * (old - dest) - cur) / ctrl.res
    mix = y + 0.2 * (1.0 - d) * (old - dest) / ctrl.res
    return torch.where(d == 0, zero, mix).clamp(-2.0, 2.0)


class Band(Recovery):
    def forward(self, obs):
        return blend(self, obs, super().forward(obs))
