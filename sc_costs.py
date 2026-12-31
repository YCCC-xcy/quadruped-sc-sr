"""SC movement-relative sustained obstruction cost and a separate evaluation integral.

The reference is the shaped translation issued *before* the transition, in the
body heading frame. Gravity, pitch and roll never project vertical motion onto
the desired horizontal direction. The next velocity is heading-local and the
four net terrain-on-foot forces are in world axes. Rotate using the respective
yaw at each end of the transition.
"""

import math

import torch


def validate_block(cfg):
    if not (
        0.0 <= cfg.block_force_start_n < cfg.block_force_full_n
        and 0.0 < cfg.block_min_speed
        and 0.0 < cfg.block_tau_s
        and all(
            map(
                math.isfinite,
                (
                    cfg.block_force_start_n,
                    cfg.block_force_full_n,
                    cfg.block_min_speed,
                    cfg.block_tau_s,
                ),
            )
        )
    ):
        raise ValueError("Invalid sustained obstruction settings")


def along(command_xy, yaw, velocity_xy, next_yaw, min_speed):
    """Return desired unit world direction, parallel speed ratio and motion mask."""
    ref = command_xy.norm(dim=-1).clamp_min(1.0e-6)
    denom = ref.clamp_min(min_speed)
    x, y = (command_xy / denom[:, None]).unbind(-1)
    cos, sin = yaw.cos(), yaw.sin()
    ux, uy = cos * x - sin * y, sin * x + cos * y
    vx, vy = velocity_xy.unbind(-1)
    c1, s1 = next_yaw.cos(), next_yaw.sin()
    parallel = (c1 * vx - s1 * vy) * ux + (s1 * vx + c1 * vy) * uy
    return ux, uy, parallel / denom, ref >= min_speed


def progress_deficit(command_xy, yaw, velocity_xy, next_yaw, min_speed, dt):
    """Evaluation only. Sum returned per-step increments for integral C_progress.

    Use shaped velocity references, including acceleration and braking above
    the low-speed cutoff. Zero-command samples contribute zero. Never added to
    the training objective.
    """
    _, _, ratio, moving = along(command_xy, yaw, velocity_xy, next_yaw, min_speed)
    return dt * (1.0 - ratio).relu().square() * moving, moving


def block_signal(command_xy, goal_xy, yaw, velocity_xy, next_yaw, forces, cfg):
    """Calculate instantaneous cost, obstruction event and timer eligibility.

    The largest opposing component over the four feet avoids cancellation by
    stance thrust. A foot can simultaneously experience friction and obstacle
    load, so this signal by itself is not evidence of a blocked swing.
    """
    ux, uy, ratio, moving = along(
        command_xy, yaw, velocity_xy, next_yaw, cfg.block_min_speed
    )
    # While shaping a stop, reversal or speed change, skip this extra cost.
    # shape_reference snaps exactly to the goal as soon as slew limits permit.
    active = moving & ((command_xy - goal_xy).abs().amax(-1) <= 1.0e-5)
    oppose = -(forces[..., 0] * ux[:, None] + forces[..., 1] * uy[:, None]).amin(-1)
    x = (
        (oppose - cfg.block_force_start_n)
        / (cfg.block_force_full_n - cfg.block_force_start_n)
    ).clamp(0.0, 1.0)
    weight = x.square() * (3.0 - 2.0 * x)
    # Backsliding can exceed 1, as in the relative-deficit objective.
    deficit = (1.0 - 2.0 * ratio).relu().square()
    event = active & (oppose > cfg.block_force_start_n) & (ratio < 0.5)
    return weight * deficit * active, event, active


def persistence(previous, event, active, dt, cfg):
    """Causal exponential occupancy. Bridge brief releases, clear on command changes."""
    decay = math.exp(-dt / cfg.block_tau_s)
    return torch.where(active, decay * previous + (1.0 - decay) * event, 0.0).detach()


def torque_cost(tau, limits, cfg):
    """Per-axis cost, before applying the global reward weight and dt once.

    Keep the original Nm² term below the soft zone. Compare the *unclipped*
    load fraction against both thresholds. Squared excesses have continuous
    first derivatives, including when crossing the harder boundary.
    """
    value = tau.abs()
    if cfg.torque_cost_mode == "legacy":
        v = value.clamp(max=cfg.torque_clip)
        soft_nm = (v - cfg.torque_soft_factor * limits).relu()
        return (
            v.square()
            + cfg.torque_over_soft_scale * soft_nm.square()
            + cfg.torque_over_hard_scale
            * v.square()
            * (v >= cfg.torque_hard_factor * limits)
        )
    if cfg.torque_cost_mode != "applied_fraction":
        raise ValueError("Unknown torque cost")
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    ratio = value / limits
    soft = (ratio - cfg.torque_soft_factor).relu()
    hard = (ratio - cfg.torque_hard_factor).relu()
    return value.square() + cfg.torque_excess_unit_nm**2 * (
        cfg.torque_over_soft_scale * soft.square()
        + cfg.torque_over_hard_scale * hard.square()
    )


def shape_reference(current, goal, dt, cfg, factor=None):
    """One causal control step. Limit the norm of the planar increment in
    units of each axis' slew allowance. Zero crossing takes its own tick."""
    reversing = current * goal < 0.0
    target = goal.masked_fill(reversing, 0.0)
    delta = target - current
    slowing = target.abs() < current.abs()
    accel, brake, angular_accel, angular_brake = cfg.motion_limits
    gain = dt if factor is None else (factor * dt)[:, None]
    budget = torch.where(slowing[:, :2], brake, accel) * gain
    xy = delta[:, :2]
    ratio2 = (xy / budget).square().sum(-1, keepdim=True)
    planar = torch.where(
        ratio2 <= 1.0,
        target[:, :2],
        current[:, :2] + xy * ratio2.clamp_min(1.0).rsqrt(),
    )
    rate = torch.where(slowing[:, 2:], angular_brake, angular_accel) * gain
    yaw = torch.where(
        delta[:, 2:].abs() <= rate,
        target[:, 2:],
        current[:, 2:] + delta[:, 2:].sign() * rate,
    )
    return torch.cat((planar, yaw), -1)


def operator_goal(cfg, previous, bounds, r):
    """Random goal events, motor control is never sampled here.
    A correction or reversal preserves the other channels; time is in seconds."""
    sign_x, sign_y, sign_w = (
        torch.where(u < 0.5, -1.0, 1.0) for u in r[:, 7:10].unbind(-1)
    )
    radius = torch.where(
        r[:, 10] < 0.22,
        1.0,
        torch.where(r[:, 10] < 0.48, 0.035 + 0.165 * r[:, 11], 0.20 + 0.80 * r[:, 11]),
    )
    # Independent axis, planar diagonal and pure pivot choices.
    axis = r[:, 3]
    angle = r[:, 12] * 1.5707963267948966
    dx = torch.where(axis < 0.30, 1.0, torch.where(axis < 0.60, 0.0, angle.cos()))
    dy = torch.where(axis < 0.30, 0.0, torch.where(axis < 0.60, 1.0, angle.sin()))
    pivot = axis >= 0.86
    x = (dx * sign_x * radius).masked_fill(pivot, 0.0)
    y = (dy * sign_y * radius).masked_fill(pivot, 0.0)
    # Most joystick turns have unit amplitude limits. Preserve occasional training-range turns.
    yaw_amp = torch.where(r[:, 13] < 0.16, bounds[:, 2, 1], 1.0)
    w = sign_w * yaw_amp * torch.where(pivot, radius, 0.05 + 0.95 * r[:, 2])
    w = w.masked_fill(~pivot & (r[:, 6] < cfg.dynamic_zero_yaw), 0.0)
    px, py, pw = previous.unbind(-1)
    active = previous.abs().amax(-1) > 0.0
    legacy = torch.where(active, r[:, 14], 0.0)
    # Of non-stop changes from motion, 50% redraw, 20% fine planar edit,
    # 15% yaw edit, 10% reversal and 5% change speed without turning.
    fine = (legacy >= 0.50) & (legacy < 0.70)
    edit_y = r[:, 15] < 0.5
    yaw_edit = (legacy >= 0.70) & (legacy < 0.85)
    reverse = (legacy >= 0.85) & (legacy < 0.95)
    resize = legacy >= 0.95
    delta = 0.03 + 0.32 * r[:, 0]
    x = torch.where(fine, px + (~edit_y) * sign_x * delta, x)
    y = torch.where(fine, py + edit_y * sign_y * delta, y)
    w = torch.where(fine, pw, w)
    fresh = torch.stack((x, y, w), -1)
    turn = (sign_w * radius).masked_fill(r[:, 1] < 0.30, 0.0)
    changed = torch.where(yaw_edit[:, None], torch.stack((px, py, turn), -1), fresh)
    changed = torch.where(reverse[:, None], -previous, changed)
    changed = torch.where(resize[:, None], previous * (0.45 + r[:, 0:1]), changed)
    # Prevent an unintentional empty event when removing a standalone turn.
    changed = torch.where((changed.abs().amax(-1, keepdim=True) > 0.0), changed, fresh)
    changed = torch.maximum(bounds[..., 0], torch.minimum(changed, bounds[..., 1]))
    stop = active & (r[:, 4] < cfg.dynamic_stop)
    changed = changed.masked_fill(stop[:, None], 0.0)
    phase, u = r[:, 16], r[:, 5]
    limits = cfg.motion_durations

    def span(i):
        return limits[i] + (limits[i + 1] - limits[i]) * u

    duration = torch.where(
        phase < 0.25,
        span(0),
        torch.where(phase < 0.55, span(1), torch.where(phase < 0.85, span(2), span(3))),
    )
    pause = torch.where(phase < 0.45, 0.10 + 0.50 * u, 0.60 + 3.40 * u)
    timer = torch.where(stop, pause, duration)
    # In dynamic rows the otherwise unused forward marker stores a rate perturbation.
    offset = torch.where(
        r[:, 17] < cfg.motion_rate_probability, -0.20 + 0.45 * r[:, 18], 0.0
    )
    return changed, timer, stop, offset


def tracking(cfg, squared_error, reference):
    """Unit-height score. The caller applies the reward scale and dt exactly once."""
    coarse = torch.exp(-squared_error / cfg.tracking_linear_variance)
    s2 = cfg.motion_floor**2 + cfg.motion_relative**2 * reference.square().sum(-1)
    fine = s2 / (s2 + squared_error)
    return coarse + cfg.motion_precision * (fine - coarse)


def settle_progress(progress, goal, reference, planar, omega, yaw_rate, cfg, dt):
    """Count quiet time on the just-executed reference. New commands or
    perturbations clear the counter. The stored progress is dimensionless."""
    stopped = (goal.abs().amax(-1) == 0.0) & (reference.abs().amax(-1) == 0.0)
    quiet = (
        (planar.square().sum(-1) < cfg.motion_stable_speed**2)
        & (omega[:, :2].square().sum(-1) < cfg.motion_stable_rp**2)
        & (yaw_rate.abs() < cfg.motion_stable_yaw)
    )
    increment = dt / (cfg.motion_dwell + cfg.motion_rise)
    return torch.where(
        stopped & quiet, (progress + increment).clamp_max(1.0), 0.0
    ).detach()


def standing_weight(progress, cfg):
    return (
        (
            (progress * (cfg.motion_dwell + cfg.motion_rise) - cfg.motion_dwell)
            / cfg.motion_rise
        )
        .clamp(0.0, 1.0)
        .detach()
    )
