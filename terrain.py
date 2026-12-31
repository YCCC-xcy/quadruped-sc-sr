"""Single analytic description of a scene, independent of task state and MuJoCo.
SI units throughout. x = column / stair travel, y = row. Bounds are shared;
at a discontinuity the highest touching surface wins.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Tile:
    x: float
    y: float
    dx: float
    dy: float
    h: float
    a: float = 0.0
    b: float = 0.0
    material: str = "felt"
    mu: float = 1.0

    def __post_init__(self):
        if (
            not all(
                math.isfinite(x)
                for x in (
                    self.x,
                    self.y,
                    self.dx,
                    self.dy,
                    self.h,
                    self.a,
                    self.b,
                    self.mu,
                )
            )
            or min(self.dx, self.dy, self.mu) <= 0
        ):
            raise ValueError("Invalid tile")

    @property
    def bounds(self):
        return (
            self.x - self.dx / 2,
            self.x + self.dx / 2,
            self.y - self.dy / 2,
            self.y + self.dy / 2,
        )

    @property
    def span(self):
        return abs(self.a) * self.dx + abs(self.b) * self.dy

    def at(self, x, y):
        return self.h + self.a * (x - self.x) + self.b * (y - self.y)

    def vertices(self, bottom):
        pts = [
            (i * self.dx / 2, j * self.dy / 2)
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
        return [(x, y, bottom) for x, y in pts] + [
            (x, y, self.h + self.a * x + self.b * y) for x, y in pts
        ]


@dataclass(frozen=True)
class Scene:
    name: str
    tiles: tuple[Tile, ...]
    extent: tuple[float, float, float, float]
    bottom: float = 0.0
    seed: int = 0
    family: str = "grid"

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in (*self.extent, self.bottom))
            or self.bottom > 0
        ):
            raise ValueError("extent")
        for t in self.tiles:
            if t.h - 0.5 * t.span <= self.bottom + 1.0e-6:
                raise ValueError("non-positive thickness")

    def height(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        out = np.full(x.shape, self.bottom, dtype=float)
        for tile in self.tiles:
            l, r, b, t = tile.bounds
            on = (
                (x >= l - 1e-10)
                & (x <= r + 1e-10)
                & (y >= b - 1e-10)
                & (y <= t + 1e-10)
            )
            np.maximum(out, tile.at(x, y), where=on, out=out)
        return float(out) if out.ndim == 0 else out

    def serialize(self):
        return json.dumps(
            {"schema": 1, **asdict(self)},
            allow_nan=False,
            sort_keys=True,
            ensure_ascii=False,
            indent=1,
        )

    @classmethod
    def read(cls, file):
        z = json.loads(Path(file).read_text())
        if z.pop("schema") != 1:
            raise ValueError("unsupported geometry")
        z["extent"] = tuple(z["extent"])
        z["tiles"] = tuple(Tile(**q) for q in z["tiles"])
        return cls(**z)

    @property
    def key(self):
        return sha256(self.serialize().encode()).hexdigest()


def flat():
    return Scene("flat", (), (-5.4, 5.4, -5.4, 5.4))


def stair(s):
    from stairs import boxes

    tt = tuple(
        Tile((l + r) / 2, (u + v) / 2, r - l, v - u, h, material="stair")
        for l, r, u, v, h in boxes(s)
        if h > 0
    )
    return Scene(
        "straight",
        tt,
        (0.0, max(t.bounds[1] for t in tt), -s.width / 2, s.width / 2),
        family="stairs",
    )


def legacy(seed=0, level=3):
    # Exact old 10.8 m tile, including the negative half of the old noise distribution.
    if level not in range(8):
        raise ValueError("level out of range")
    k = 0.02 + 0.08 * (level / 7)
    noise = np.random.default_rng(seed).uniform(-k, k, (9, 9))
    cells = [
        Tile((i - 4) * 0.8, (j - 4) * 0.8, 0.8, 0.8, float(noise[i, j]))
        for i in range(9)
        for j in range(9)
        if abs(i - 4) > 1 or abs(j - 4) > 1
    ]
    cells.append(Tile(0.0, 0.0, 2.4, 2.4, k))
    # Fill the annulus up to the edges of the deployment test patch, without a second plane at zero.
    for sign in (-1, 1):
        cells.extend(
            (
                Tile(0.0, sign * 4.5, 10.8, 1.8, 0.0),
                Tile(sign * 4.5, 0.0, 1.8, 7.2, 0.0),
            )
        )
    return Scene(
        "legacy-grid", tuple(cells), (-3.6, 3.6, -3.6, 3.6), -1.0, int(seed), "legacy"
    )


def mixed(
    seed=0,
    level=3,
    *,
    shape=None,
    pitch=None,
    layout=None,
    fraction=None,
    contrast=None,
    slope_deg=None,
    correlation=None,
    friction=None,
    split="train",
    relief="global",
):
    """Controlled variation. Identical seed/profile replays identically. No hidden mutable RNG."""
    if level not in range(8):
        raise ValueError("level must be in 0..7")
    if split not in ("train", "dev", "test"):
        raise ValueError("bad split")
    rng = np.random.default_rng(
        [int(seed), level, {"train": 110, "dev": 220, "test": 330}[split]]
    )
    t = level / 7
    options = (
        ("islands", "bands", "scatter", "coupled")
        if split != "test"
        else ("cross", "saddle")
    )
    if layout is None:
        layout = str(rng.choice(options))
    if layout not in (
        "islands",
        "bands",
        "scatter",
        "coupled",
        "cross",
        "saddle",
        "steps",
        "ramp",
        "level",
    ):
        raise ValueError(layout)
    if shape is None:
        shape = (int(rng.integers(5, 10)), int(rng.integers(4, 8)))
    nx, ny = shape
    if min(nx, ny) < 2 or max(nx, ny) > 16:
        raise ValueError("grid size")
    w = float(
        pitch
        if pitch is not None
        else round(rng.uniform(0.5 - 0.15 * t, 0.6 - 0.05 * t), 3)
    )
    if not 0.3 <= w <= 0.8 or max(shape) * w > 7.2 + 1e-8:
        raise ValueError("grid extent")
    amp = contrast if contrast is not None else 0.06 + 0.18 * t
    deg = slope_deg if slope_deg is not None else 5 + 19 * t
    rho = correlation if correlation is not None else float(rng.uniform(0.05, 0.84))
    p = (
        fraction
        if fraction is not None
        else float(rng.uniform(0.06 + 0.16 * t, 0.2 + 0.31 * t))
    )
    if not (0 <= p <= 1 and 0 <= rho <= 1 and 0 <= deg <= 30 and 0 <= amp <= 0.4):
        raise ValueError("invalid grid parameters")
    j, i = np.indices((ny, nx))
    z = rng.uniform(-1, 1, j.shape)
    slope_field = rng.uniform(0, 1, j.shape)
    for _ in range(2):
        a0 = np.pad(z, 1, mode="edge")
        z = (1 - rho) * z + rho * (
            a0[2:, 1:-1] + a0[:-2, 1:-1] + a0[1:-1, 2:] + a0[1:-1, :-2]
        ) * 0.25
    angle = rng.uniform(-math.pi, math.pi, z.shape)
    if layout == "islands":
        slope_field -= 0.55 * (z > 0.05)
        z = np.round(z * 2) * 0.5
    elif layout == "bands":
        axis = i if seed % 2 else j
        z += np.sin(axis * 1.7)
        slope_field += 0.7 * np.sin(axis * 2.4)
        angle = np.where(axis % 2 == 0, 0, math.pi) + (seed % 2) * math.pi / 2
    elif layout == "coupled":
        angle = np.arctan2(*np.gradient(z))
        slope_field -= np.hypot(*np.gradient(z))
    elif layout == "cross":
        slope_field -= 1.5 * ((i + j) % 3 == 0)
        angle = (i + j % 2) * math.pi / 2 + math.pi / 4
    elif layout == "saddle":
        z += np.sign((i - (nx - 1) / 2) * (j - (ny - 1) / 2))
        angle = np.arctan2((ny - 1) / 2 - j, i - (nx - 1) / 2)
    if layout in ("steps", "level"):
        p = 0.0
    count = int(round(nx * ny * p))
    take = np.zeros(z.size, bool)
    take[np.argsort(slope_field.ravel())[:count]] = True
    slope = np.tan(np.deg2rad(rng.uniform(0.35, 1.0, z.shape) * deg)) * take.reshape(
        z.shape
    )
    a, b = slope * np.cos(angle), slope * np.sin(angle)
    z = (z - z.mean()) / max(np.ptp(z), 1.0e-6) * amp
    if layout == "level":
        z[:] = 0
    if layout == "steps":
        z = (i - (nx - 1) / 2) * amp * 0.5
    if layout == "ramp":
        a[:] = min(math.tan(math.radians(deg)), amp / w)
        b[:] = 0.0
        z = (i - (nx - 1) / 2) * w * a

    # Control jumps at BOTH ends of every common edge. Scale actual gradients too.
    def bound(axis, main, cross):
        left, right = (
            (slice(None, -1), slice(1, None))
            if axis == 0
            else (np.s_[:, :-1], np.s_[:, 1:])
        )
        return np.max(
            np.abs(z[right] - z[left] - 0.5 * w * (main[left] + main[right]))
            + 0.5 * w * np.abs(cross[left] - cross[right])
        )

    if relief == "local":
        # Independent local envelopes. A large corner height on one perimeter tile
        # must not flatten all other steps and ramps. Any two heights lie within amp.
        if layout in ("steps", "level", "ramp"):
            raise ValueError(
                "use global mode to preserve a continuous structured surface"
            )
        pad = 0.02 + 0.01 * t
        upper = np.full_like(z, min(0.13 + 0.21 * t, pad + amp))
        border = (i == 0) | (j == 0) | (i == nx - 1) | (j == ny - 1)
        upper[border] = np.minimum(upper[border], 0.08 + 0.16 * t)
        span = w * (np.abs(a) + np.abs(b))
        scale = np.minimum(1.0, (upper - pad) / np.maximum(1.0e-9, span))
        a *= scale
        b *= scale
        half = span * scale * 0.5
        u = (z - z.min()) / max(1.0e-9, np.ptp(z))
        z = np.clip(pad + (u * 1.35 - 0.175) * amp, pad + half, upper - half)
    elif relief == "global":
        jump = max(bound(0, b, a), bound(1, a, b))
        ratio = min(1.0, amp / max(1e-9, jump))
        z *= ratio
        a *= ratio
        b *= ratio
        z -= np.min(z - 0.5 * w * (abs(a) + abs(b)))
        # The approach from the surrounding floor is itself an edge. Without this
        # check even a continuous gentle ramp can have an impassable high end.
        pad = 0.025 + 0.04 * t
        tallest = z + 0.5 * w * (np.abs(a) + np.abs(b))
        border = np.max(np.r_[tallest[0], tallest[-1], tallest[:, 0], tallest[:, -1]])
        gain = min(
            1.0,
            (0.08 + 0.16 * t - pad) / max(1e-9, border),
            (0.13 + 0.21 * t - pad) / max(1.0e-9, tallest.max()),
        )
        z = z * gain + pad
        a *= gain
        b *= gain
    else:
        raise ValueError("invalid relief mode")
    mu = friction if friction is not None else (1.0, 1.0)
    if not 0 < mu[0] <= mu[1] <= 2.0:
        raise ValueError("mu range")
    cells = []
    for y, x in np.ndindex(ny, nx):
        mat = "wood" if rng.random() < 0.16 else "felt"
        cells.append(
            Tile(
                (x - (nx - 1) / 2) * w,
                (y - (ny - 1) / 2) * w,
                w,
                w,
                float(z[y, x]),
                float(a[y, x]),
                float(b[y, x]),
                mat,
                float(rng.uniform(*mu)),
            )
        )
    name = f"{split}-{layout}-L{level}" + ("-local" if relief == "local" else "")
    return Scene(
        name,
        tuple(cells),
        (-nx * w / 2, nx * w / 2, -ny * w / 2, ny * w / 2),
        seed=int(seed),
        family=layout,
    )
