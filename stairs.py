"""SC P0. Deterministic finite-width stairs and body-independent world paths; SI units."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, floor, isfinite, pi, radians, sin

import numpy as np

SECTORS = 24
LANDING = 2.5
CLEAR = 0.74

# Generic example footprint. Supply geometry for the chosen model before sampling.
FOOT_R = 0.025
FEET_XY = ((0.3, 0.18), (0.3, -0.18), (-0.3, 0.18), (-0.3, -0.18))


def wrap(x):
    return (x + pi) % (2 * pi) - pi


def sector_of(theta):
    if not isfinite(theta):
        raise ValueError("nonfinite angle")
    return floor((theta % (2 * pi)) * SECTORS / (2 * pi) + 0.5 + 1.0e-12) % SECTORS


def sector_angle(index, seed):
    """Stratified uniform sampling, sector zero centered on travel; angles in radians."""
    if not isinstance(index, (int, np.integer)) or not 0 <= index < SECTORS:
        raise ValueError("index must be in 0..23")
    rng = np.random.default_rng([int(seed), int(index), 214])
    return wrap((index + rng.random() - 0.5) * 2 * pi / SECTORS)


@dataclass(frozen=True)
class Stair:
    height: float
    depth: float
    width: float
    count: int

    def __post_init__(self):
        if not isinstance(self.count, (int, np.integer)) or self.count < 2:
            raise ValueError("invalid count")
        if (
            not all(isfinite(x) for x in (self.height, self.depth, self.width))
            or self.height <= 0
            or self.depth < 0.18
            or self.width < 1.8
        ):
            raise ValueError("invalid geometry for this robot")

    @property
    def last(self):
        return self.depth * (self.count - 1)

    @property
    def top(self):
        return self.height * self.count


def fixed():
    """Historical test dimensions in SC-v1.2/play.py order. No claims of surveyed width."""
    return [
        Stair(h * 0.01, d * 0.01, 2.0, n)
        for n, h, d in [(4, 22, 30), (5, 18, 25), (6, 22, 25), (6, 18, 25)]
    ]


def random_stair(seed: int, level: int = 3) -> Stair:
    """Generate one non-anchor flight. Limits are consistent with the SC curriculum."""
    bands = (
        (5, 8),
        (8, 12),
        (12, 15),
        (15, 18),
        (18, 20),
        (20, 22),
        (22, 24),
        (24, 25),
    )
    if not isinstance(level, (int, np.integer)) or not 0 <= level < 8:
        raise ValueError("level must be 0..7")
    rng = np.random.default_rng([int(seed), int(level), 291])
    h = int(rng.integers(bands[level][0] * 10, bands[level][1] * 10 + 1))
    steps = int(rng.integers(4, 9 if h >= 220 else 11))
    lo = 240 if h >= 230 else 230 if h >= 200 and steps >= 8 else 200
    depth = int(rng.integers(lo, 351))
    width = int(rng.integers(200, 341))
    return Stair(h * 0.001, depth * 0.001, width * 0.01, steps)


def boxes(stair):
    """Boxes have a common bottom at z=0. Adjacent spans share only a face."""
    d, w = stair.depth, stair.width * 0.5
    return [
        (
            i * d,
            (i + 1) * d if i < stair.count - 1 else stair.last + LANDING,
            -w,
            w,
            (i + 1) * stair.height,
        )
        for i in range(stair.count)
    ]


@dataclass
class Route:
    spawn: tuple[float, float, float]
    yaw: float
    waypoints: list[tuple[float, float]]
    side: int
    kind: str
    travel: str
    sector: int

    @property
    def path(self):
        return [self.spawn[:2], *self.waypoints]


def route(stair, kind, theta, seed, travel="up", *, feet_xy=FEET_XY, lateral_only=None):
    """Spawn on a landing. theta is relative to the travel axis, independent of path."""
    if travel not in ("up", "down") or kind not in ("axial", "front", "side"):
        raise ValueError("unknown route")
    rng = np.random.default_rng([int(seed), 1082])
    w = stair.width / 2.0
    sgn = 1 if rng.random() < 0.5 else -1
    gap = float(rng.uniform(1.12, 1.78))
    xend = stair.last + float(rng.uniform(1.06, 1.43))
    lim = min(0.15, w - CLEAR - 0.005)
    yaw = wrap(theta + (pi if travel == "down" else 0.0))
    if kind == "axial":
        y = sgn * float(rng.uniform(0.01, lim))
        path = [(-gap, y), (xend, y)]
    elif kind == "front":
        # Choose a crossing point on the front edge, constrain slope by BOTH footprint
        # and landing. Use the same world travel angle before and throughout the flight.
        cap = min(w - 0.585, 0.39)
        angle_min = radians(5)
        angle_max = min(radians(16), atan2(cap + lim, xend))
        if angle_min > angle_max:
            raise ValueError("flight too long or narrow for front diagonal")
        slope = float(np.tan(rng.uniform(angle_min, angle_max)))
        yend = -sgn * float(
            rng.uniform(max(0.0, xend * slope - cap), min(lim, xend * slope))
        )
        path = [(-gap, yend + sgn * (xend + gap) * slope), (xend, yend)]
    else:
        # First cross the side of the LOWEST tread with the most advanced nominal toe.
        # Using the base to target that surface would move a foot across a 2–3 step wall.
        # Inward travel s = w - side*y, x(s) = x_edge + slope*s.
        # At foot i's edge crossing s = side * y_i, hence x_i = x_edge +
        # foot_x_i + slope*side*foot_y_i. Keep EVERY lateral crossing below step 2.
        p = [
            (x * cos(yaw) - y * sin(yaw), sgn * (x * sin(yaw) + y * cos(yaw)))
            for x, y in feet_xy
        ]
        lead, sy = max(p)
        inner = float(rng.uniform(0.01, lim))
        lateral = rng.random() < 0.10 if lateral_only is None else lateral_only
        for k in range(128):
            aim = 0.04 + (stair.depth - 0.08) * float(rng.uniform(0.06, 0.88))
            cap = min(1.0, (0.85 * stair.depth - aim + lead) / (w - inner - sy))
            for dx, dy in p:
                if dy > sy:
                    cap = min(cap, (stair.depth - 0.04 - aim + lead - dx) / (dy - sy))
            if cap <= 0:
                continue
            slope = (
                0.0
                if lateral
                else cap * float(rng.uniform(0.48 if k < 32 else 0.1, 0.98))
            )
            xedge = aim - lead - slope * sy
            # A different toe can enter through the front first. Reject it or
            # a simultaneous corner crossing even though the leading toe is legal.
            entries = []
            for dx, dy in p:
                xx = xedge + dx + slope * dy
                if xx >= 0:
                    entries.append((dy, xx))
                elif slope:
                    entries.append((-(xedge + dx) / slope, xx))
            first = min(z[0] for z in entries)
            if min(v for ds, v in entries if ds < first + 0.010) >= 0.04:
                break
        else:
            raise ValueError("no feasible first low-side approach")
        path = [
            (xedge - gap * slope, sgn * (w + gap)),
            (xedge + (w - inner) * slope, sgn * inner),
            (xend, sgn * inner),
        ]
    if travel == "down":
        path.reverse()
    return Route(
        (*path[0], stair.top if travel == "down" else 0.0),
        yaw,
        path[1:],
        sgn if kind == "side" else 0,
        kind,
        travel,
        sector_of(theta),
    )


def command(r, segment, speed, *, heading=None):
    """World segment vector projected into the body at the original yaw or yaw reference."""
    if segment not in range(len(r.waypoints)) or not isfinite(speed) or speed < 0:
        raise ValueError("invalid segment or speed")
    p, q = r.path[segment : segment + 2]
    phi = atan2(q[1] - p[1], q[0] - p[0]) - (r.yaw if heading is None else heading)
    return (speed * cos(phi), speed * sin(phi), 0.0)


@dataclass(frozen=True)
class Entry:
    kind: str = "missed"
    edge: str = "none"
    side: int = 0
    leg: int = -1
    frame: int = -1
    support: int = -1
    step: int = 0
    sector: int = -1
    incidence: float = float("nan")
    via_load: bool = False
    crossing: tuple[float, float] | None = None
    landed: int = 0


def classify_entry(
    stair,
    feet,
    loaded=None,
    travel="up",
    dt=0.02,
    *,
    centers=None,
    yaws=None,
    radius=FOOT_R,
):
    """First supported approach (last supported exit for down), preserving original time.
    feet: [T,4,3] world foot centers. loaded: bools or upward normal force, N.
    No first contact data -> 'short'/'missed'; never substitute nominal route labels.
    """
    if travel not in ("up", "down") or not isfinite(dt) or not 0 < dt <= 0.05:
        raise ValueError("bad travel/dt")
    f = np.asarray(feet, dtype=float)
    if f.ndim != 3 or f.shape[1:] != (4, 3) or not np.isfinite(f).all():
        raise ValueError("bad feet")
    n = len(f)
    w = stair.width * 0.5
    upper = stair.last + LANDING
    down = travel == "down"
    c = f[:, :, :2].mean(1) if centers is None else np.asarray(centers, dtype=float)
    y = None if yaws is None else np.asarray(yaws, dtype=float)
    if c.ndim != 2 or c.shape[0] != n or c.shape[1] < 2 or not np.isfinite(c).all():
        raise ValueError("bad centers")
    if y is not None and (y.shape != (n,) or not np.isfinite(y).all()):
        raise ValueError("bad yaw")
    if loaded is not None:
        a = np.asarray(loaded)
        if a.shape != (n, 4) or not np.isfinite(a).all():
            raise ValueError("bad loads")
        a = (
            a.astype(bool)
            if a.dtype.kind in "biu" and np.all((a == 0) | (a == 1))
            else a > 5.0
        )
    if n < 2:
        return Entry(kind="short")
    if down:
        f = f[::-1]
        c = c[::-1]
        if loaded is not None:
            a = a[::-1]

    def original(i):
        return int(n - 1 - i if down else i)

    x, b, z = f.transpose(2, 0, 1)
    inside = (x >= 0) & (x <= upper) & (abs(b) <= w)
    level = np.clip(np.floor(x / stair.depth + 1e-10).astype(int) + 1, 1, stair.count)
    above = z - radius - level * stair.height
    present = inside & (abs(above) <= (0.025 if loaded is not None else 0.012))
    if loaded is not None:
        present &= a
    else:
        # A near-surface swing alone does not qualify. Require 40 ms in the top band.
        length = max(2, int(np.ceil(0.04 / dt - 1e-9)) + 1)
        if length > n:
            return Entry(kind="short")
        present[: n - length + 1] = np.lib.stride_tricks.sliding_window_view(
            present, length, axis=0
        ).all(-1)
        present[n - length + 1 :] = False
    candidates = []
    for i, leg in zip(*np.nonzero(inside[1:] & ~inside[:-1])):
        # A foot that retreats before bearing weight cannot steal another foot's entry.
        stop = min(n, i + 2 + int(np.ceil(0.7 / dt)))
        ok = np.flatnonzero(
            present[i + 1 : stop, leg]
            & np.logical_and.accumulate(inside[i + 1 : stop, leg])
        )
        if not len(ok):
            continue
        j = int(i + 1 + ok[0])
        x0, b0 = f[i, leg, :2]
        dx, dy = f[i + 1, leg, :2] - f[i, leg, :2]
        hits = []
        if x0 < 0:
            hits.append((-x0 / dx, "front", 0))
        if x0 > upper:
            hits.append(((upper - x0) / dx, "back", 0))
        if abs(b0) > w:
            sign = 1 if b0 > 0 else -1
            hits.append(((sign * w - b0) / dy, "side", sign))
        alpha, edge, side = max(hits)
        xx, yy = x0 + alpha * dx, b0 + alpha * dy
        if min(xx, upper - xx) < 0.015 and w - abs(yy) < 0.015:
            edge = "corner"
        firststep = max(1, min(stair.count, int(floor((xx + 1e-9) / stair.depth)) + 1))
        k = int(i + 1)
        m = max(1, int(round(0.18 / dt)))
        px, py = c[min(n - 1, k + m), :2] - c[max(0, k - m), :2]
        a0 = atan2(py, px)
        if edge == "corner":
            kind = "ambiguous"
        elif edge == "back" or firststep > 1:
            kind = "skip"
        elif edge == "side":
            kind = "side"
        elif px < 0.03:
            kind = "ambiguous"
        else:
            kind = "front" if abs(degrees(a0)) >= 4 else "axial"
        sec = -1 if y is None else sector_of(y[original(k)] - (pi if down else 0.0))
        record = Entry(
            kind,
            edge,
            side,
            int(leg),
            original(k),
            original(j),
            firststep,
            sec,
            a0,
            loaded is not None,
            (float(xx), float(yy)),
            int(level[j, leg]),
        )
        candidates.append((i + alpha, j, record))
    if not candidates:
        return Entry("short" if inside[0].any() else "missed")
    candidates.sort(key=lambda item: (item[0], item[1], item[2].leg))
    dt0, _, rec = candidates[0]
    if any(
        (ts - dt0) * dt <= 0.005 and r.edge != rec.edge for ts, _, r in candidates[1:]
    ):
        from dataclasses import replace

        return replace(rec, kind="ambiguous")
    return rec
