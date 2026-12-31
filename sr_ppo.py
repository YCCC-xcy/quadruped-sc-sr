"""PPO continuation on a vector environment. Wrap the local simulator behind collect()."""

import math

import numpy as np
import torch

from sr import ACTOR, CRITIC, Critic

LEARN = dict(teacher_weight=2.5, teacher_ramp=250, readout_trust=2.0, refresh=500)
SCALES = dict(fast=1.0, readout=0.2, low=0.5, hidden2=0.1, hidden4=0.1)

LOGNC = 0.5 * math.log(2 * math.pi)


def lp(x, m, l):
    return (-0.5 * ((x - m) * (-l).exp()).square() - l - LOGNC).sum(-1)


def gae(rew, done, v, last, gamma, lam):
    adv = torch.empty_like(v)
    carry = torch.zeros_like(last)
    future = last
    for t in reversed(range(len(v))):
        mask = (~done[t]).float()
        carry = rew[t] + gamma * mask * future - v[t] + gamma * lam * mask * carry
        adv[t] = carry
        future = v[t]
    return adv, adv + v


class PPO:
    def __init__(self, cfg, actor, teacher, device="cpu", critic=None):
        self.cfg = C = cfg
        self.actor = act = actor.to(device)
        self.teacher = teacher
        self.critic = (critic if critic is not None else Critic(cfg, act)).to(device)
        self.logstd = torch.nn.Parameter(
            torch.full((12,), math.log(0.1), device=device)
        )
        self.lr = C["lr"]
        act.requires_grad_(True)
        act.net[0].requires_grad_(False)
        self.groups = dict(
            fast=[*act.fast.parameters(), self.logstd],
            readout=list(act.net[6].parameters()),
            low=list(act.low.parameters()),
            hidden2=list(act.net[2].parameters()),
            hidden4=list(act.net[4].parameters()),
        )
        self.scales = SCALES.copy()
        if cfg.get("train_encoder", False):
            act.net[0].requires_grad_(True)
            self.groups["encoder"] = list(act.net[0].parameters())
            self.scales["encoder"] = 0.1
        self.optpi = torch.optim.Adam(
            [
                {"params": params, "lr": self.lr * self.scales[key]}
                for key, params in self.groups.items()
            ]
        )
        self.optv = torch.optim.Adam(self.critic.parameters(), lr=0.001)
        self.n = C["num_envs"]
        self.h = C["horizon"]
        self.k = self.n * self.h

        def buf(*shape, dtype=torch.float):
            return torch.empty((self.h, self.n, *shape), device=device, dtype=dtype)

        self.ob = buf(CRITIC)
        self.means = buf(12)
        self.actions = buf(12)
        self.old_lp = buf()
        self.rew = buf()
        self.v = buf()
        self.dones = buf(dtype=torch.bool)
        self.term = buf(dtype=torch.bool)

        self.anchor_w = act.net[6].weight.detach().clone()
        self.anchor_b = act.net[6].bias.detach().clone()
        self.targets = torch.empty_like(self.means)
        self.weight = torch.empty_like(self.rew)

        def record(module, args, y):
            self.last_x = args[0]
            self.last_o = y

        self.hook = act.net[6].register_forward_hook(record)

    def aux_loss(self, indices):
        bounded = 2 * torch.tanh(self.last_o * 0.5)
        w = self.weight.view(-1)[indices]
        label = self.targets.view(-1, 12)[indices]
        # Aggregate per action dimension. Keep the denominator bounded for short all-rescue batches.
        align = (((bounded - label).square().mean(1)) * w).sum() / w.sum().clamp_min(
            0.12 * len(w)
        )
        anchor = 2 * torch.tanh(
            0.5
            * torch.nn.functional.linear(
                self.last_x.detach(), self.anchor_w, self.anchor_b
            )
        )
        # Match the initial final layer on moving states. The original fast layer remains free for PPO.
        frozen_feature = 2 * torch.tanh(
            0.5
            * torch.nn.functional.linear(
                self.last_x.detach(), self.actor.net[6].weight, self.actor.net[6].bias
            )
        )
        keep = ((frozen_feature - anchor).square().mean(1) * (1.0 - w)).mean()
        return align, keep

    @torch.no_grad()
    def collect(self, env):
        self.l0 = self.logstd.detach().clone()
        sig = self.l0.exp()
        for t in range(self.h):
            targets, weight, _ = env.advice(self.teacher)
            self.targets[t].copy_(targets)
            self.weight[t].copy_(weight)
            self.ob[t].copy_(env.privileged())
            mu = self.actor(self.ob[t, :, :ACTOR])
            v = self.critic(self.ob[t])
            self.v[t] = v
            a = mu + sig * torch.randn_like(mu)
            self.means[t] = mu
            self.actions[t] = a
            self.old_lp[t] = lp(a, mu, self.l0)
            reward, done, fail, ids = env.step(a)
            self.dones[t] = done
            self.term[t] = fail
            if len(ids):
                # Truncated episodes bootstrap from their *pre-reset* successor only.
                bootstrap = self.critic(env.privileged()[ids].nan_to_num())
                reward[ids] += torch.where(
                    fail[ids], 0.0, self.cfg["discount"] * bootstrap
                )
            self.rew[t] = reward
            env.reset_done(ids)
        self.last = self.critic(env.privileged())

    def learn(self, iteration):
        cfg = self.cfg
        adv, ret = gae(
            self.rew, self.dones, self.v, self.last, cfg["discount"], cfg["gae_lambda"]
        )
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1.0e-8)
        flat = lambda t: t.flatten(0, 1)
        obs, mus, act, old_lp, weights, targets = map(
            flat, [self.ob, self.means, self.actions, self.old_lp, adv, ret]
        )
        a_params = list(self.actor.parameters()) + [self.logstd]
        stats = []
        logaux = []
        teach_coef = LEARN["teacher_weight"] * min(
            1.0,
            0.15
            + 0.85
            * (max(0, iteration - self.cfg.get("teacher_origin", 7000)))
            / LEARN["teacher_ramp"],
        )
        progress = min(1.0, iteration / 1800)
        # Preserve the SR-1500 exploration range initially, then reduce the upper envelope.
        low = 0.05
        hi = 0.50 - 0.36 * progress
        entropy_coef = 0.001 * (1 - progress) + 0.0002
        c = cfg["clip"]
        anchor = self.l0
        rates = {}
        for group, (key, mult) in zip(
            self.optpi.param_groups, self.scales.items(), strict=True
        ):
            group["lr"] = self.lr * mult
            rates["lr_" + key] = group["lr"]
            assert all(
                t is other
                for t, other in zip(group["params"], self.groups[key], strict=True)
            )
        for group in self.optv.param_groups:
            group["lr"] = max(0.00015, min(0.001, self.lr * 1.8))
        for ep in range(cfg["epochs"]):
            order = torch.randperm(self.k, device=obs.device).view(
                cfg["minibatches"], -1
            )
            for ii in order:
                x = obs[ii]
                mu = self.actor(x[:, :ACTOR])
                l = self.logstd
                logp = lp(act[ii], mu, l)
                ratio = (logp - old_lp[ii]).exp()
                surrogate = torch.minimum(
                    ratio * weights[ii], ratio.clamp(1.0 - c, 1.0 + c) * weights[ii]
                )
                policy_loss = -surrogate.mean()
                entropy = (l + 0.5 + LOGNC).sum()
                loss = policy_loss - entropy_coef * entropy
                align, anchor_cost = self.aux_loss(ii)
                loss = loss + teach_coef * align + LEARN["readout_trust"] * anchor_cost
                logaux.append(torch.stack([align.detach(), anchor_cost.detach()]))
                val = self.critic(x)
                vloss = 0.5 * (val - targets[ii]).square().mean()
                with torch.no_grad():
                    kl = (
                        (
                            (l - anchor)
                            + 0.5
                            * ((2 * anchor).exp() + (mus[ii] - mu).square())
                            * (-2 * l).exp()
                            - 0.5
                        )
                        .sum(-1)
                        .mean()
                    )
                    frac = ((ratio - 1.0).abs() > c).float().mean()
                self.optpi.zero_grad(set_to_none=True)
                self.optv.zero_grad(set_to_none=True)
                (loss + vloss).backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    a_params, cfg["max_grad"], foreach=True
                )
                vn = torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), cfg["max_grad"], foreach=True
                )
                self.optpi.step()
                self.optv.step()
                self.logstd.data.clamp_(math.log(low), math.log(hi))
                stats.append(
                    torch.stack(
                        [policy_loss.detach(), vloss.detach(), kl, frac, gn, vn]
                    )
                )
            mean_kl = float(torch.stack(stats[-cfg["minibatches"] :])[:, 2].mean())
            if mean_kl > 3.0 * cfg["kl_target"]:
                break
        if mean_kl > 1.65 * cfg["kl_target"]:
            self.lr = max(1.5e-5, self.lr * 0.78)
        elif mean_kl < 0.70 * cfg["kl_target"]:
            self.lr = min(0.0002, self.lr * 1.16)
        with torch.no_grad():
            metrics = (
                torch.cat(
                    [
                        torch.stack(stats).mean(0),
                        torch.stack(
                            [
                                self.logstd.exp().mean(),
                                self.logstd.exp().min(),
                                self.logstd.exp().max(),
                                self.rew.mean(),
                                self.v.mean(),
                                self.dones.sum().float(),
                                self.term.sum().float(),
                                (1 - (ret - self.v).var() / (ret.var() + 1.0e-8)),
                                self.means.square().mean().sqrt(),
                            ]
                        ),
                    ]
                )
                .cpu()
                .numpy()
            )
        if not np.all(np.isfinite(metrics)):
            raise FloatingPointError(f"PPO epoch {iteration} {metrics}")
        keys = "actor_loss critic_loss kl clipfrac pi_norm v_norm std stdmin stdmax reward_with_timeout value boundaries failures explained mean_action_rms".split()
        extra = torch.stack(logaux).mean(0).detach().cpu().tolist()
        assert np.isfinite(extra).all()
        if "encoder" not in self.groups and self.actor.net[0].weight.grad is not None:
            raise AssertionError("frozen layer")
        for name, params in self.groups.items():
            assert all(p.grad is not None for p in params)
            # exclude exploration from the reported fast-layer gradient
            rates["grad_" + name] = float(torch.linalg.vector_norm(params[0].grad))
        assert np.isfinite(list(rates.values())).all()
        return dict(
            zip(keys, map(float, metrics)),
            **rates,
            lr=self.lr,
            epochs=ep + 1,
            kl_last=mean_kl,
            teacher_mse=extra[0],
            trust_mse=extra[1],
            teacher_weight=teach_coef,
            active_weight=float(self.weight.mean()),
            head_lr=self.optpi.param_groups[1]["lr"],
        )
