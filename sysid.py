"""CPU-only single-axis identification, without hardware interfaces."""

import argparse
import csv
import ctypes as ct
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

TWO_PI = 2.0 * math.pi
_ODE_LIB = None
_BUILD = tempfile.TemporaryDirectory()


def _get_ode_lib():
    global _ODE_LIB
    if _ODE_LIB is not None:
        return _ODE_LIB
    root = Path(__file__).resolve().parent
    src = root / "torque_ode.cpp"
    so = Path(_BUILD.name) / "libtorque_ode.so"
    so.parent.mkdir(parents=True, exist_ok=True)
    if not so.exists() or src.stat().st_mtime > so.stat().st_mtime:
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)],
            check=True,
        )
    lib = ct.CDLL(str(so))
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.rollout_torque_ode.argtypes = [
        ct.c_int,
        arr,
        arr,
        arr,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        arr,
    ]
    lib.rollout_torque_ode.restype = ct.c_int
    _ODE_LIB = lib
    return lib


def load_trial_csv(p: Path) -> dict:
    cols = {
        k: []
        for k in (
            "t_rel_s",
            "pd_ns",
            "rx_ns",
            "tx_ns",
            "q_ref_rad",
            "v_ref_rad_s",
            "kp",
            "kd",
            "q_rad",
            "dq_rad_s",
            "tau_cmd_nm",
            "tau_meas_proxy_nm",
        )
    }
    phases = []
    with p.open() as f:
        for r in csv.DictReader(f):
            phases.append(r["phase"])
            for k in cols:
                cols[k].append(float(r[k]))
    out = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}
    out["phase"] = np.asarray(phases)
    out["name"] = p.stem
    return out


def analyze_constant_velocity_ramps(ramp_trials: list[dict]) -> dict:
    """Whole-revolution-averaged steady-state regression: tau_cmd ≈ b*dq + c*sign(dq)."""
    points = []
    for tr in ramp_trials:
        for ph, sgn in (("ramp_pos_steady", +1.0), ("ramp_neg_steady", -1.0)):
            idx = np.flatnonzero(tr["phase"] == ph)
            if len(idx) < 50:
                continue
            # Trim 0.15 s settle at start/end of steady segment, then take integer full revolutions
            trim = min(75, len(idx) // 10)
            idx = idx[trim : len(idx) - trim]
            q_seg = tr["q_rad"][idx]
            total_rad = abs(q_seg[-1] - q_seg[0])
            n_full = int(math.floor(total_rad / TWO_PI))
            if n_full >= 1:
                target_rad = n_full * TWO_PI
                end_rel = int(np.searchsorted(np.abs(q_seg - q_seg[0]), target_rad))
                idx = idx[: max(20, min(len(idx), end_rel + 1))]
            v_mean = float(np.mean(tr["dq_rad_s"][idx]))
            tau_mean = float(np.mean(tr["tau_cmd_nm"][idx]))
            tau_std = float(np.std(tr["tau_cmd_nm"][idx]))
            points.append(
                dict(
                    run=tr["name"],
                    dir="pos" if sgn > 0 else "neg",
                    n_samples=len(idx),
                    full_revs=n_full,
                    v_mean=v_mean,
                    tau_mean=tau_mean,
                    tau_std=tau_std,
                )
            )

    if len(points) < 4:
        return dict(points=points, b_ramp=None, c_ramp=None)

    vs = np.array([p["v_mean"] for p in points])
    ts = np.array([p["tau_mean"] for p in points])
    # Fit odd model: tau = b * v + c * sign(v) (plus check directional offset c_pos, c_neg)
    X = np.column_stack([vs, np.sign(vs)])
    coef, *_ = np.linalg.lstsq(X, ts, rcond=None)
    b_fit, c_fit = float(coef[0]), float(coef[1])
    pred = X @ coef
    resid_rmse = float(np.sqrt(np.mean((ts - pred) ** 2)))

    # Directional check
    pos_m = vs > 0
    neg_m = vs < 0
    b_pos, c_pos = (
        np.polyfit(vs[pos_m], ts[pos_m], 1) if np.sum(pos_m) >= 2 else (np.nan, np.nan)
    )
    b_neg, c_neg = (
        np.polyfit(-vs[neg_m], -ts[neg_m], 1)
        if np.sum(neg_m) >= 2
        else (np.nan, np.nan)
    )
    return dict(
        points=points,
        b_ramp=b_fit,
        c_ramp=c_fit,
        resid_rmse_nm=resid_rmse,
        b_pos=float(b_pos),
        c_pos=float(c_pos),
        b_neg=float(b_neg),
        c_neg=float(c_neg),
    )


def simulate_recorded_trial(
    tr: dict, theta, delay_ms: float, vs: float = 0.12
) -> np.ndarray:
    """Fast native C++17 torque-layer closed-loop rollout on recorded (q_ref, kp, kd) timeline."""
    J, b, c = float(theta[0]), float(theta[1]), float(theta[2])
    q_ref = np.ascontiguousarray(tr["q_ref_rad"], dtype=np.float64)
    kp = np.ascontiguousarray(tr["kp"], dtype=np.float64)
    kd = np.ascontiguousarray(tr["kd"], dtype=np.float64)
    if (
        q_ref.ndim != 1
        or not len(q_ref)
        or kp.shape != q_ref.shape
        or kd.shape != q_ref.shape
        or np.shape(tr["q_rad"]) != q_ref.shape
    ):
        raise ValueError("need aligned vectors")
    if not (0 <= delay_ms <= 100 and J > 0 and b >= 0 and c >= 0 and vs > 0):
        raise ValueError("invalid dynamics")
    q_hat = np.empty(len(q_ref), dtype=np.float64)
    rc = _get_ode_lib().rollout_torque_ode(
        len(q_ref),
        q_ref,
        kp,
        kd,
        float(tr["q_rad"][0]),
        J,
        b,
        c,
        float(vs),
        float(delay_ms),
        20.0,
        q_hat,
    )
    if rc != 0:
        return np.full(len(q_ref), np.nan)
    return q_hat


def fit(trials, delays=range(11), method="lsq"):
    """Fit on training runs only. Profile integer delay separately from J,b,c."""
    if not trials:
        raise ValueError("empty training set")
    lower = np.array([0.002, 0.0, 0.02])
    upper = np.array([0.12, 1.5, 3.0])
    rows = []
    for delay in delays:

        def residual(theta):
            r = np.concatenate(
                [simulate_recorded_trial(t, theta, delay) - t["q_rad"] for t in trials]
            )
            if not np.isfinite(r).all():
                return np.full_like(r, 1e4)
            return r

        if method == "lsq":
            pars = least_squares(
                residual, [0.04, 0.12, 0.5], bounds=(lower, upper), x_scale="jac"
            ).x
        elif method == "cma":
            from cmaes import CMA

            best = (float("inf"), None)
            for seed in (24, 1224, 2026):
                opt = CMA(
                    mean=np.zeros(3),
                    sigma=0.52,
                    seed=seed,
                    population_size=10,
                    bounds=np.tile([-1.0, 1.0], (3, 1)),
                )
                for _ in range(80):
                    group = []
                    for _ in range(opt.population_size):
                        u = opt.ask()
                        trial = lower + (u + 1) * 0.5 * (upper - lower)
                        loss = float(np.mean(residual(trial) ** 2))
                        group.append((u, loss))
                        if loss < best[0]:
                            best = loss, trial.copy()
                    opt.tell(group)
                    if opt.should_stop():
                        break
            pars = best[1]
        else:
            raise ValueError(method)
        rows.append(
            dict(
                delay_ms=int(delay),
                J_b_c=pars.tolist(),
                rmse_rad=float(np.sqrt(np.mean(residual(pars) ** 2))),
            )
        )
    return min(rows, key=lambda a: a["rmse_rad"])


def synthetic(freq):
    t = np.arange(1000) / 500.0
    ref = 0.35 * np.sin(2 * np.pi * freq * t) + 0.08 * np.sin(19 * t)
    tr = dict(
        q_ref_rad=ref,
        kp=np.full_like(t, 35.0),
        kd=np.full_like(t, 1.3),
        q_rad=np.zeros_like(t),
    )
    tr["q_rad"] = simulate_recorded_trial(tr, [0.052, 0.16, 0.45], 3.0)
    return tr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, nargs="+")
    parser.add_argument("--test", type=Path, nargs="*", default=[])
    parser.add_argument("--method", choices=["lsq", "cma"], default="lsq")
    args = parser.parse_args()
    if args.test and not args.train:
        parser.error("provide --train as well")
    if args.train and set(x.resolve() for x in args.train) & set(
        x.resolve() for x in args.test
    ):
        parser.error("train/test overlap")
    data = [load_trial_csv(f) for f in args.train] if args.train else [synthetic(0.85)]
    test = [load_trial_csv(f) for f in args.test] if args.train else [synthetic(1.65)]
    for trial in data + test:
        if "pd_ns" in trial and not np.allclose(
            np.diff(trial["pd_ns"]), 2e6, rtol=0.05
        ):
            raise ValueError("expected 500 Hz, without missed samples")
    result = fit(data, method=args.method)
    result["test_rmse_rad"] = [
        float(
            np.sqrt(
                np.mean(
                    (
                        simulate_recorded_trial(r, result["J_b_c"], result["delay_ms"])
                        - r["q_rad"]
                    )
                    ** 2
                )
            )
        )
        for r in test
    ]
    print(json.dumps(result, indent=2))
