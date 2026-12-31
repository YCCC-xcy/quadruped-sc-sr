"""Yaw-aligned SC height samples. This order is an input contract for the WM and critic."""

import torch

CENTERED_LAYOUT = "body_centered_v1"
# Keep the existing nine central columns (-25 ... +55 cm) in place. Six
# previously redundant forward slots now look behind the body. The MLP
# consumes columns by index, not sorted distance. Reflection flips rows.
X_CM = (
    -25,
    -15,
    -5,
    5,
    15,
    25,
    35,
    45,
    55,
    -35,
    75,
    -45,
    -55,
    105,
    -75,
    -105,
    -145,
    145,
)
Y_CM = (-55, -30, -20, -10, 0, 10, 20, 30, 55)


def _layout(cfg):
    name = getattr(cfg, "scan_layout", "legacy")
    if name == CENTERED_LAYOUT:
        if (
            tuple(cfg.scan_size_m) != (2.9, 1.1)
            or cfg.scan_forward_offset_m != 0.0
            or cfg.scan_resolution_m != 0.1
            or cfg.privileged_rear_columns != 0
        ):
            raise ValueError(
                "body_centered_v1 requires 2.9 by 1.1 m, zero offset and rear columns, 0.1 m near spacing"
            )
    elif name != "legacy":
        raise ValueError(f"Unknown SC scan_layout {name!r}")
    return name


def scan_grids(cfg, device):
    """Return the shared scan and the legacy extended grid for compatibility."""
    if _layout(cfg) == CENTERED_LAYOUT:
        xs = torch.tensor(X_CM, device=device, dtype=torch.float32) / 100
        ys = torch.tensor(Y_CM, device=device, dtype=torch.float32) / 100
        points = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(-1, 2)
        return points, points

    size_x, size_y = cfg.scan_size_m
    resolution = cfg.scan_resolution_m
    xs = (
        torch.arange(round(size_x / resolution) + 1, device=device) * resolution
        - size_x / 2
    )
    ys = (
        torch.arange(round(size_y / resolution) + 1, device=device) * resolution
        - size_y / 2
    )
    points = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(-1, 2)
    points[:, 0] += cfg.scan_forward_offset_m
    columns = torch.arange(1, cfg.privileged_rear_columns + 1, device=device)
    rear_x = points[0, 0] - columns * resolution
    rear = torch.stack(torch.meshgrid(rear_x, ys, indexing="xy"), -1).reshape(-1, 2)
    return points, torch.cat((points, rear))


def scan_metadata(cfg):
    """Do not advertise nonuniform coordinates as a single uniform resolution."""
    if _layout(cfg) == CENTERED_LAYOUT:
        return dict(
            layout=CENTERED_LAYOUT,
            x_m=[x / 100 for x in X_CM],
            y_m=[y / 100 for y in Y_CM],
            near_resolution_m=cfg.scan_resolution_m,
            uniform=False,
        )
    return dict(resolution_m=cfg.scan_resolution_m)
