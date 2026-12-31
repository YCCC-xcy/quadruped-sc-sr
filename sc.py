"""Independent PyTorch implementation of the SC interface and symmetry."""

import torch
from torch import nn


def split(x, g):
    first = x * torch.randint(0, 2, x.shape, generator=g).float().mul_(0.25).add_(0.375)
    return torch.cat([first, x - first], 1)


def widen(m, g):
    result = {}
    for k, v in m.items():
        if k.startswith("prop_encoder."):
            if k in ("prop_encoder.network.3.weight", "prop_encoder.network.6.weight"):
                v = split(v, g)
            v = torch.cat([v, v], 0)
        if k == "actor.network.0.weight":
            assert v.shape == (512, 111)
            v = torch.cat([split(v[:, :32], g), v[:, 32:]], 1)
        result[k] = v
    return result


class Dense(nn.Module):
    def __init__(self, widths, norm=False):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                if norm:
                    layers.append(nn.LayerNorm(b))
                layers.append(nn.ELU())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Locomotion(nn.Module):
    terms = (3, 3, 3, 12, 12, 12, 2)

    def __init__(self, small=False):
        super().__init__()
        swap = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        reflection = [-1.0, 1.0, 1.0] * 4
        last = torch.arange(470).split([10 * n for n in self.terms])
        self.register_buffer(
            "current_frame_indices",
            torch.cat([g[-n:] for g, n in zip(last, self.terms)]),
        )
        self.register_buffer("action_permutation", torch.tensor(swap))
        self.register_buffer("action_signs", torch.tensor(reflection))
        self.register_buffer(
            "observation_permutation",
            torch.tensor(
                list(range(9)) + [i + j for j in (9, 21, 33) for i in swap] + [45, 46]
            ),
        )
        self.register_buffer(
            "observation_signs",
            torch.tensor(
                [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
                + reflection * 3
                + [-1.0, 1.0]
            ),
        )
        self.register_buffer(
            "heightmap_permutation", torch.arange(162).view(9, 18).flip(0).flatten()
        )
        self.register_buffer("velocity_signs", torch.tensor([1.0, -1.0, 1.0]))
        self.normalizer = nn.Module()
        self.normalizer.register_buffer("count", torch.zeros(()))
        self.normalizer.register_buffer("mean", torch.zeros(470))
        self.normalizer.register_buffer("var", torch.ones(470))
        d = 32 if small else 64
        self.prop_encoder = Dense([470, 4 * d, 2 * d, d], True)
        self.height_encoder = Dense([162, 64, 32, 32], True)
        self.actor = Dense([d + 79, 512, 256, 128, 12])

    def paired(self, h):
        x = h.reshape(-1, 10, 47)
        both = torch.cat(
            [x, x[..., self.observation_permutation] * self.observation_signs]
        )
        return torch.cat([t.flatten(1) for t in both.split(self.terms, -1)], -1)

    @torch.no_grad()
    def calibrate(self, history):
        x = self.paired(history)
        self.normalizer.mean.copy_(x.mean(0))
        self.normalizer.var.copy_(x.var(0, unbiased=False))
        self.normalizer.count.fill_(len(x))

    def predict(self, history, height=None):
        x = (self.paired(history) - self.normalizer.mean) / (
            self.normalizer.var.sqrt() + 0.01
        )
        h = self.prop_encoder(x)
        if height is None:
            z = x.new_zeros((len(x), 32))
        else:
            z = self.height_encoder(
                torch.cat([height, height[:, self.heightmap_permutation]])
            ).tanh()
        raw = self.actor(torch.cat([h, x[:, self.current_frame_indices], z], 1))
        a, b = raw.chunk(2)
        v, w = h[:, :3].chunk(2)
        return (a + b[:, self.action_permutation] * self.action_signs) * 0.5, (
            v + w * self.velocity_signs
        ) * 0.5

    def forward(self, history):
        return self.predict(history)[0]
