"""Training-only reward state. No stage, simulator state or budget is sent to the actor."""

import math

import torch

FAST, LAND, RISE = 0, 1, 2


def transition(stage, quiet, up, h, v, base, nf, forced, quiet_frames):
    # Keep a single knee touch recoverable. Require more evidence before switching to buffering.
    down = (base > 5.0) | (up < 0.42) | ((nf > 5.0) & (h < 0.24))
    low = (
        (v[:, :3].square().sum(1) < 0.24**2)
        & (v[:, 3:6].square().sum(1) < 0.85**2)
        & (v[:, 6:].abs().amax(1) < 3.0)
        & ~forced
        & (nf > 5.0)
        & (h < 0.31)
    )
    quiet = torch.where(low, quiet + 1, 0)
    stage = torch.where((stage == FAST) & down, LAND, stage)
    # Recovery from a tumble may go straight to a crouch with foot-only support.
    supported = (
        (up > 0.75)
        & (h > 0.22)
        & (nf <= 5.0)
        & (~forced)
        & (v[:, 3:6].square().sum(1) < 2.0**2)
    )
    stage = torch.where(
        (stage == LAND) & ((quiet >= quiet_frames) | supported), RISE, stage
    )
    return stage, quiet


def reward(e, action, up, height, feet, nf, stable, forced, contact):
    p = e.env
    z = p.meas
    q = p.q
    v = p.v
    c = e.cfg
    fast = e.stage == FAST
    rise = e.stage == RISE
    # Only a new independent perturbation after verified standing re-opens rescue.
    new_push = (e.ages - 1 == e.start_new) & e.ever & (up > 0.91) & (height > 0.38)
    e.stage = torch.where(new_push, FAST, e.stage)
    fast = fast | new_push
    rise = rise & ~new_push
    landing = ~(fast | rise)
    # Pay the triggering impact under the old mode. The agent cannot erase it by falling.
    next_stage, e.quiet = transition(
        e.stage, e.quiet, up, height, v, z[:, 9], nf, forced, c["buffer_quiet_frames"]
    )
    first = e.ages == 1
    initial = e.ages <= c["initial_steps"]
    e.rise_age = torch.where(rise, e.rise_age + 1, 0)
    align = 0.5 * (up + 1.0)
    upright = torch.exp(-3.0 * (1.0 - up))
    level = ((height - 0.09) / (e.ref - 0.09)).clamp(0.0, 1.0)
    gate = upright * torch.exp(-((height - e.ref) / 0.081).square())
    posture = torch.exp(-((q[:, 7:] - e.q0) / e.stds).square().mean(1))
    calm = torch.exp(-2.8 * v[:, :3].square().sum(1) - 0.35 * v[:, 3:6].square().sum(1))
    support = (feet / 4.0) * (~contact)
    high = (
        0.70 * level * (0.24 + 0.76 * upright)
        + gate * (0.70 + 0.65 * posture + 1.1 * calm + 0.5 * support)
        + 0.25 * stable.float()
    )
    # Temper the time preference for rising. Stable final support still dominates inert poses.
    urgency = torch.where(
        fast,
        1.0,
        torch.where(landing, 0.08, 0.22 + 0.52 * (e.rise_age / 110.0).clamp_max(1.0)),
    )
    orientation = 0.70 * align + 0.65 * upright
    gain = torch.where(
        fast,
        orientation + 0.24 * support,
        torch.where(landing, 0.24 * align + 0.42 * calm, 0.54 * orientation),
    )
    gain = gain + urgency * high

    # Actual simulator states (unclipped), not the bounded encoder signal.
    def excess(value, ref):
        return (value / ref - 1.0).relu().clamp_max(3.0).square()

    impact = (
        excess(nf, c["nonfoot_n"])
        + 0.6 * excess(z[:, 10], 650.0)
        + 0.55 * excess(z[:, 21], 1900.0)
    )
    speed = excess(z[:, 18], c["slow_dq"]) + 0.35 * (
        v[:, 6:].square().mean(1) / 80.0
    ).clamp_max(5.0)
    spin = excess(z[:, 19], c["slow_omega"])
    power = excess(z[:, 11], c["slow_power"]) + 0.30 * (z[:, 12] / 900.0).clamp_max(5.0)
    margin = ((e.soft_lo - q[:, 7:]).relu() + (q[:, 7:] - e.soft_hi).relu()).sum(1)
    bounds = margin + 2.0 * (z[:, 20] / 0.05).clamp_max(3.0).square()
    step = (p.target - e.last).abs()
    jump = step.amax(1)
    rate = (step / e.delta).square().mean(1)
    # Penalize per-axis peak and distributed changes. Torque uses applied actuator_force,
    # including the jump from SC's last clipped torque at t=0.
    tau_cost = (z[:, 16] / 22.0).square() + z[:, 17] / 32.0
    early = (1.0 + first.float() * 1.5) * initial
    handoff = early * (
        0.28 * (jump / 0.70).square().clamp_max(10.0) + 0.19 * rate + 0.15 * tau_cost
    )
    shared = (
        0.012 * action.square().mean(1)
        + 0.05 * (z[:, 12] / 900.0).clamp_max(5.0)
        + 0.14 * margin
    )
    rescue = (
        0.105 * rate
        + 0.075 * speed
        + 0.045 * impact
        + 0.024 * power
        + 0.014 * tau_cost
        + 1.45 * (contact & ~e.touch).float()
        + 1.2 * (next_stage == LAND).float()
        + 0.055 * contact
    )
    buffer = (
        0.14 * rate
        + 0.25 * speed
        + 0.23 * power
        + 0.18 * spin
        + 0.38 * impact
        + 0.15 * bounds
        + 0.15 * excess(z[:, 22], 1.1)
        + 0.035 * tau_cost
    )
    careful = (
        0.25 * rate
        + 0.40 * speed
        + 0.32 * power
        + 0.23 * spin
        + 0.22 * impact
        + 0.27 * bounds
        + 0.045 * tau_cost
        + 0.08 * excess(jump, 0.45)
    )
    weight = 0.35 + 0.65 * e.progress
    cost = shared + torch.where(
        fast, rescue, weight * torch.where(landing, buffer, careful)
    )
    cost += weight * torch.where(fast, 0.62, 1.0) * handoff
    e.stage = next_stage

    # Training diagnostics, aggregated over complete episodes separately by reset source.
    def peak(index, value):
        e.stat[:, index] = torch.maximum(e.stat[:, index], value)

    peak(12, torch.rad2deg(jump) * first)
    peak(13, z[:, 15] * first)
    peak(14, torch.rad2deg(jump) * initial)
    peak(15, z[:, 16] * initial)
    peak(16, z[:, 18])
    peak(17, z[:, 19])
    peak(18, torch.rad2deg(z[:, 20]))
    e.stat[:, 19] += fast.float() * 0.02
    e.stat[:, 20] += landing.float() * 0.02
    e.stat[:, 21] += rise.float() * 0.02
    peak(22, ((e.streak == 25) & ~e.ever) * e.ages * 0.02)
    peak(23, (up < 0.5).float())
    peak(24, (z[:, 18] > 6 * math.pi).float())
    peak(25, (z[:, 21]))
    peak(26, ((~e.ever) & (base_contact(z) | contact)).float())
    return gain - cost


def base_contact(z):
    return z[:, 9] > 5.0
