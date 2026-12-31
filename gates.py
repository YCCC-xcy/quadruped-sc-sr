"""Causal takeover and return classifiers. Feed ten chronological frames."""

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from geometry import reach


class Risk(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.register_buffer("pr", r.pr.float().clone())
        self.register_buffer("q0", r.q0.float().clone())
        self.register_buffer("scale", r.scale.float().clone())
        self.register_buffer(
            "noise",
            torch.tensor(
                [0.035] * 3 + [0.012] * 3 + [0.006] * 12 + [0.24] * 12 + [0.0] * 12,
                dtype=torch.float32,
            ),
        )
        # velocity, direction of gravity, tilt rate, joint deflection/velocity, target errors,
        # pose and trend of the four feet. No time since push, impulse, or contacts.
        n = self.feat(torch.zeros(1, 423)).size(1)
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("div", torch.ones(n))
        self.net = nn.Sequential(
            nn.Linear(n, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def feat(self, x):
        h = x[:, :420].reshape(-1, 10, 42)
        w = h[:, :, :3]
        g = h[:, :, 3:6]
        q = h[:, :, 6:18]
        xy = (g[:, :, :2].square().sum(2) + 0.0009).sqrt()
        out = (g[:, :, 0] * w[:, :, 1] - g[:, :, 1] * w[:, :, 0]) / xy
        w2 = w[:, :, :2].square().sum(2).sqrt()
        acc = w[:, 1:] - w[:, :-1]
        # Pad two vectors for the history features, using actual feedback angles and gravity.
        span = reach(q + self.q0, g, self.pr, torch)
        err = h[:, :, 30:] * self.scale - q
        norm = lambda t: torch.linalg.vector_norm(t, dim=-1, keepdim=True)
        f = torch.cat(
            [
                w,
                g,
                xy.unsqueeze(-1),
                out.unsqueeze(-1),
                w2.unsqueeze(-1),
                span,
                span.amax(2, keepdim=True),
                norm(err),
                norm(h[:, :, 18:30]),
            ],
            -1,
        )
        return torch.cat(
            [
                x[:, 420:],
                f[:, -1],
                f[:, -2],
                f[:, -4],
                f[:, -7],
                acc[:, -1],
                w[:, -1] - w[:, -4],
                q[:, -1],
                h[:, -1, 18:30],
                err[:, -1],
                span[:, -1] - span[:, -2],
                span[:, -1] - span[:, -4],
                err[:, -1] - err[:, -2],
                h[:, -1, 18:30] - h[:, -2, 18:30],
            ],
            dim=1,
        )

    def score(self, f):
        return self.net(((f - self.center) / self.div).clamp(-6.0, 6.0)).squeeze(-1)

    def forward(self, x):
        return torch.sigmoid(self.score(self.feat(x)))


class ReturnMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(420))
        self.register_buffer("spread", torch.ones(420))
        self.body = nn.Sequential(
            nn.Linear(420, 128),
            nn.ELU(),
            nn.Dropout(0.07),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1),
        )

    def logit(self, x):
        return self.body(((x - self.center) / self.spread).clamp(-6.0, 6.0)).squeeze(-1)

    def forward(self, x):
        return self.logit(x).sigmoid()

    @torch.no_grad()
    def fit_normalizer(self, x):
        # shared across the ten time slices, fixed across refreshes
        frames = x.view(-1, 42)
        lower = x.new_tensor(
            [0.3] * 3 + [0.08] * 3 + [0.08] * 12 + [0.45] * 12 + [0.25] * 12
        )
        self.center.copy_(frames.mean(0).repeat(10))
        self.spread.copy_(torch.maximum(lower, frames.std(0)).repeat(10))


def weights(split, uid, w, part):
    ids = np.flatnonzero(split == part)
    groups, ix = np.unique(uid[ids], return_inverse=True)
    total = torch.zeros(len(groups), dtype=torch.double).index_add_(
        0, torch.tensor(ix), w[ids]
    )
    return ids, w[ids] / w[ids].sum(), w[ids] / total[ix] / len(groups)


def bce(z, y):
    return fn.binary_cross_entropy_with_logits(z.double(), y.double(), reduction="none")


class PairRisk(nn.Module):
    """Append feet's relative depth, depth trend and observed variation over three frames."""

    def __init__(self, old):
        super().__init__()
        state = old.state_dict()
        for field in ("pr", "q0", "scale", "noise"):
            self.register_buffer(field, state[field].clone())
        self.register_buffer("first", torch.tensor([0, 0, 0, 1, 1, 2]))
        self.register_buffer("second", torch.tensor([1, 2, 3, 2, 3, 3]))
        assert len(state["center"]) in (141, 159)
        broad = len(state["center"]) == 141
        self.register_buffer(
            "center", torch.cat([state["center"][:141], torch.zeros(18)])
        )
        self.register_buffer(
            "div",
            torch.cat(
                [state["div"][:141], torch.tensor([0.09] * 6 + [0.8] * 6 + [0.035] * 6)]
            ),
        )
        self.net = nn.Sequential(
            nn.Linear(159, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        if broad:
            # State restoration initially reproduces every original logit. Learning can use all columns.
            state["net.0.weight"] = fn.pad(state["net.0.weight"], (0, 18))
            state.update(
                center=self.center, div=self.div, first=self.first, second=self.second
            )
        self.load_state_dict(state, strict=True)

    def feat(self, x):
        legacy = Risk.feat(self, x)
        h = x[:, :420].reshape(-1, 10, 42)[:, -3:]
        depths = reach(h[:, :, 6:18] + self.q0, h[:, :, 3:6], self.pr, torch)
        dz = depths.index_select(-1, self.first) - depths.index_select(-1, self.second)
        return torch.cat(
            (legacy, dz[:, -1], (dz[:, -1] - dz[:, 0]) / 0.04, dz.amax(1) - dz.amin(1)),
            dim=-1,
        )

    def logit(self, x):
        return self.net(
            ((self.feat(x) - self.center) / self.div).clamp(-6.0, 6.0)
        ).squeeze(-1)

    def forward(self, x):
        return self.logit(x).sigmoid()


def raw_model(name, base):
    if name == "take":
        return PairRisk(base).eval()
    net = ReturnMLP().eval()
    net.load_state_dict(base.state_dict(), strict=True)
    for p in net.body[0].parameters():
        p.requires_grad_(False)
    return net


SETTINGS = dict(
    steps=72,
    near_prior=0.027,
    weight_anchor=0.035,
    lr_take=[0.00020, 0.00035, 0.0014],
    lr_back=[0.00014, 0.0013],
    loss="equal-source BCE + logit drift + parameter drift",
)


def fit(name, data, reference, steps=None, *, cold=False):
    """Use CPU tensors and split by prefix. Return the best calibrated gate and history."""
    if name not in ("take", "back"):
        raise ValueError(name)
    steps = steps if steps is not None else (112 if name == "take" else 90)
    x, y, w, split, uid = data
    n = len(uid)
    if (
        x.shape != (n, 423 if name == "take" else 420)
        or y.shape != (n,)
        or w.shape != (n,)
        or steps < 1
    ):
        raise ValueError("shape or step count")
    if set(split) != {"train", "cal"} or set(uid[split == "train"]) & set(
        uid[split == "cal"]
    ):
        raise ValueError("invalid prefix split")
    if (
        not all(torch.isfinite(t).all() for t in (x, y, w))
        or not ((w > 0) & (y >= 0) & (y <= 1)).all()
    ):
        raise ValueError("invalid labels")
    w = w.double()
    reference = reference.eval()
    gate = raw_model(name, reference)
    before = reference(x).detach()
    with torch.no_grad():
        initial = gate.logit(x)
        torch.testing.assert_close(initial.sigmoid(), before, atol=4e-6, rtol=2e-6)
        if name == "take":
            features = ((gate.feat(x) - gate.center) / gate.div).clamp(-6.0, 6.0)
            net = gate.net
        else:
            features = ((x - gate.center) / gate.spread).clamp(-6.0, 6.0)
            net = gate.body
    levels = (0, 2, 4) if name == "take" else (3, 5)
    rates = SETTINGS["lr_" + name]
    if cold and name == "back":
        levels = (0, 3, 5)
        rates = [0.0003, *rates]
        net[0].requires_grad_(True)
    groups = [dict(params=net[k].parameters(), lr=lr) for k, lr in zip(levels, rates)]
    old = [copy.deepcopy(net[k]).requires_grad_(False) for k in levels]
    opt = torch.optim.Adam(groups)
    train, _, wt = weights(split, uid, w, "train")
    cal, _, wc = weights(split, uid, w, "cal")
    assert set(uid[train]).isdisjoint(uid[cal])

    def drift(j):
        return sum(
            (a - b).square().sum()
            for a, b in zip(net[levels[j]].parameters(), old[j].parameters())
        )

    history = []
    best = None
    for step in range(steps + 1):
        with torch.no_grad():
            z = net(features).flatten()
            val = float(wc @ bce(z[cal], y[cal]))
            row = dict(
                step=step,
                train_loss=float(wt @ bce(z[train], y[train])),
                cal_loss=val,
                cal_mean=float(wc @ z[cal].sigmoid().double()),
                cal_brier=float(wc @ (z[cal].sigmoid() - y[cal]).double().square()),
                shift_mean=float((z.sigmoid() - before).abs().mean()),
            )
            row.update(
                {f"delta_{k}": float(drift(j).sqrt()) for j, k in enumerate(levels)}
            )
            history.append(row)
            if step and (best is None or val < best["cal_loss"]):
                best = copy.deepcopy(
                    dict(**row, state=gate.state_dict(), optimizer=opt.state_dict())
                )
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        z = net(features[train]).flatten()
        regularize = sum(drift(i) for i in range(len(levels)))
        loss = (
            wt
            @ (
                bce(z, y[train])
                + SETTINGS["near_prior"] * (z - initial[train]).double().square()
            )
            + SETTINGS["weight_anchor"] * regularize
        )
        loss.backward()
        row.update(
            {
                f"grad_{k}": math.sqrt(
                    sum(float(v.grad.square().sum()) for v in net[k].parameters())
                )
                for k in levels
            }
        )
        nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    gate.load_state_dict(best["state"])

    return gate.eval(), history, best["step"]
