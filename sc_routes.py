"""Training-only velocity goals. No environment object, no external clock, no future observations."""

import math

import torch

# Rough uses two previously unused context slots. Positive code = 4*(mode-1)+axis+1.
# Phases use the non-dynamic forward marker (0 approach, 1 transition, 2 resumed).
TRIGGER = 25
CODE = 27


def unpack(context):
    raw = context[:, CODE]
    mode = torch.ceil(raw * 0.25)
    angle = torch.remainder(raw - 1.0, 4.0) * (math.pi * 0.5)
    return mode, angle


def along(angle, heading, speed):
    delta = angle - heading
    return torch.stack(
        [speed * delta.cos(), speed * delta.sin(), torch.zeros_like(speed)], -1
    )


def initial(context, heading, goal, timer, stand, marker, cfg):
    mode, angle = unpack(context)
    active = mode > 0.0
    u = torch.rand_like(heading)
    lo, hi = cfg.guided_speed_range
    speed = torch.where(
        u < 0.32, 0.70, torch.where(u < 0.48, 1.0, lo + (hi - lo) * torch.rand_like(u))
    )
    guided = along(angle, heading, speed)
    spatial = context[:, CODE] == -1.0
    bank = context[:, CODE] == -2.0
    first = along(torch.atan2(context[:, 20], context[:, 19]), heading, context[:, 25])
    guided = torch.where(spatial[:, None], first, guided)
    goal = torch.where(bank[:, None], 0.0, goal)
    timer = torch.where(bank, 0.60, timer)
    stand = stand | bank
    marker = torch.where(bank, 0.0, marker)
    active = active | spatial
    return (
        torch.where(active[:, None], guided, goal),
        torch.where(active, 30.0, timer),
        stand & ~active,
        torch.where(active, 0.0, marker),
    )


def advance(state, heading, goal, timer, stand, marker, override, dt):
    context = state.context
    mode, angle = unpack(context)
    active = (mode > 0.0) & ~override
    relative = state.physical[:, 70:72] - context[:, 16:18]
    position = relative[:, 0] * angle.cos() + relative[:, 1] * angle.sin()
    phase = state.memory[:, 16]
    change = active & (mode >= 2.0) & (phase == 0.0) & (position >= context[:, TRIGGER])
    resume = active & (phase == 1.0) & (state.memory[:, 13] <= dt + 1e-6)
    # Only the event predicates depend on position. Direction and heading are training
    # command state, never computed from or fed back through predicted body attitude.
    a = torch.rand_like(timer)
    b = torch.rand_like(timer)
    speed = torch.where(
        mode == 2.0, 0.0, torch.where(mode == 3.0, 0.22 + 0.22 * a, 0.52 + 0.22 * a)
    )
    correction = torch.where(mode == 4.0, torch.where(b > 0.5, 0.24, -0.24), 0.0)
    target = along(angle + correction, heading, speed)
    resumed = along(angle, heading, 0.54 + 0.46 * b)
    g = torch.where(
        change[:, None],
        target,
        torch.where(resume[:, None], resumed, state.memory[:, 54:57]),
    )
    duration = torch.where(mode == 2.0, 0.42 + 1.15 * b, 0.40 + 0.46 * b)
    remaining = torch.where(change, duration, torch.where(resume, 30.0, timer))
    updated = torch.where(change, 1.0, torch.where(resume, 2.0, phase))
    spatial = (context[:, CODE] == -1.0) & ~override
    u, v, dx, dy, pivot, end, rate = context[:, 19:26].unbind(1)
    qx, qy = relative.unbind(1)
    passed = (u * qx + v * qy >= pivot) | (phase >= 1.0)
    done = (dx * qx + dy * qy >= end) & ((pivot > 90.0) | passed) | (phase >= 2.0)
    rx = torch.where(passed, dx, u)
    ry = torch.where(passed, dy, v)
    goal2 = along(torch.atan2(ry, rx), heading, rate)
    goal = torch.where(spatial[:, None], torch.where(done[:, None], 0.0, goal2), goal)
    stand = torch.where(spatial, done, stand)
    marker = torch.where(spatial, torch.where(done, 2.0, passed.float()), marker)
    timer = torch.where(spatial, 30.0, timer)
    return (
        torch.where(active[:, None], g, goal),
        torch.where(active, remaining, timer),
        torch.where(active, (mode == 2.0) & (updated == 1.0), stand),
        torch.where(active, updated, marker),
    )
