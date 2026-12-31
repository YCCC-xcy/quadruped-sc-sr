"""Portable SC learner for supervised dynamics and gradients through imagined rollouts.

This reference uses observation deltas and a replaceable reward callback. It has
no dependency on the private simulation adapter or on third-party runner code.
"""

import torch
from torch import nn
from torch.nn import functional as F

from sc import Dense


class Dynamics(nn.Module):
    def __init__(self, widths=(1024, 1024, 1024)):
        super().__init__()
        # A shared model predicts frame deltas, linear velocity, contact
        # forces and joint load. The event head learns failure logits.
        self.state = Dense([470 + 12 + 162, *widths, 47 + 3 + 12 + 12])
        self.event = Dense([470 + 12 + 162, 256, 128, 1])

    def forward(self, h, a, scan):
        u = torch.cat([h, a, scan], 1)
        d, v, f, tau = self.state(u).split([47, 3, 12, 12], 1)
        return (
            torch.cat([h[:, 47:], h[:, -47:] + d], 1),
            v,
            f.view(-1, 4, 3),
            tau,
            self.event(u).flatten(),
        )


def optimize(loss, optimizer, model):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item()


def fit_world(model, opt, batch):
    """Use aligned [steps,batch,...] samples. Never regress across a reset."""
    h = batch["history"][0]
    losses = []
    for j, a in enumerate(batch["action"]):
        h, v, f, tau, z = model(h, a, batch["scan"][j])
        target = batch["next_frame"][j]
        loss = F.mse_loss(h[:, -47:], target) + F.mse_loss(v, batch["velocity"][j])
        loss += F.smooth_l1_loss(f / 100, batch["forces"][j] / 100) + F.smooth_l1_loss(
            tau / 30, batch["torque"][j] / 30
        )
        loss += F.binary_cross_entropy_with_logits(z, batch["failure"][j].float())
        losses.append(loss)
        if j + 1 < len(batch["action"]):
            h = torch.where(
                batch["reset"][j, :, None].bool(), batch["history"][j + 1], h
            )
    return optimize(torch.stack(losses).mean(), opt, model)


class SCTrainer:
    """Freeze world and value parameters during policy gradients, preserving input gradients."""

    def __init__(self, policy, world, config):
        self.policy = policy
        self.world = world
        self.cfg = config
        self.value = Dense([470 + 162, *config["critic_hidden"], 1]).to(
            next(policy.parameters()).device
        )
        lr = config["learning_rate"]
        self.actor_opt = torch.optim.Adam(
            policy.parameters(), lr=lr * config["actor_lr_scale"]
        )
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.world_opt = torch.optim.Adam(world.parameters(), lr=lr)

    def update(self, batch, reward, steps=None):
        wm = fit_world(self.world, self.world_opt, batch)
        # Recorded scans are exogenous in this reference trainer. Use a dynamic terrain
        # adapter in place of the fixed scan tape for a long-horizon experiment.
        scans = batch["scan"]
        steps = min(self.cfg["horizon"], len(scans)) if steps is None else steps
        if not 1 <= steps <= len(scans):
            raise ValueError("invalid rollout length")
        h = batch["history"][0].detach()
        locked = [*self.world.parameters(), *self.value.parameters()]
        flags = [q.requires_grad for q in locked]
        try:
            for q in locked:
                q.requires_grad_(False)
            data = []
            for i in range(steps):
                scan = scans[i]
                a, vhat = self.policy.predict(h)
                nxt, v, f, tau, z = self.world(h, a, scan)
                x = torch.cat([h, scan], 1)
                next_x = torch.cat([nxt, scans[min(i + 1, len(scans) - 1)]], 1)
                r = reward(h, a, nxt, v, f, tau)
                if r.shape != z.shape:
                    raise ValueError("reward must return one scalar per item")
                data.append(
                    (
                        x.detach(),
                        r,
                        self.cfg["gamma"] * torch.sigmoid(-z),
                        self.value(next_x).flatten(),
                    )
                )
                h = nxt
            g = data[-1][-1]
            returns = []
            for x, r, discount, b in reversed(data):
                g = r + discount * ((1 - self.cfg["lam"]) * b + self.cfg["lam"] * g)
                returns.append(g)
            targets = torch.cat(returns[::-1])
            _, velocity = self.policy.predict(batch["history"].flatten(0, 1))
            sup = F.mse_loss(velocity, batch["current_velocity"].flatten(0, 1))
            actor = optimize(
                -targets.mean() + self.cfg["velocity_loss_coef"] * sup,
                self.actor_opt,
                self.policy,
            )
        finally:
            for q, flag in zip(locked, flags):
                q.requires_grad_(flag)
        values = self.value(torch.cat([x for x, *_ in data])).flatten()
        critic = optimize(
            F.mse_loss(values, targets.detach()), self.value_opt, self.value
        )
        return dict(world=wm, actor=actor, critic=critic)
