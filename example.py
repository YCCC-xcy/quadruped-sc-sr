"""Synthetic transport fixture. Values are arbitrary and carry no physics claims."""

import torch

from geometry import Geometry


def geometry():
    return Geometry.synthetic()


def batch(policy, index, device):
    rng = torch.Generator(device=device).manual_seed(319 + index)

    def rand(*d):
        return torch.randn(4, 16, *d, generator=rng, device=device)

    hist = rand(10, 47)
    nxt = rand(47)
    for i in range(1, 4):
        hist[i] = torch.cat([hist[i - 1, :, 1:], nxt[i - 1, :, None]], 1)
    return dict(
        history=hist.flatten(2),
        next_frame=nxt,
        action=rand(12),
        scan=rand(162),
        velocity=rand(3),
        current_velocity=rand(3),
        torque=rand(12),
        forces=rand(4, 3),
        failure=rand() > 2,
        reset=torch.zeros_like(rand()),
    )


def reward(h, a, nxt, v, f, tau):
    return (
        torch.exp(-4 * (h[:, -41:-39] - v[:, :2]).square().sum(1))
        - 0.005 * a.square().mean(1)
        - 0.0001 * tau.square().sum(1)
    )


def recovery(cfg, device):
    if device != "cpu":
        raise ValueError("fixture uses CPU")
    from test_pipeline import ToyBatch

    cfg.update(num_envs=8, horizon=4, epochs=1, minibatches=2)
    return ToyBatch(), None, geometry()
