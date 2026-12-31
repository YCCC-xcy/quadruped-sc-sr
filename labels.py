"""Offline fork scoring. Supply a matched simulator continuation for each branch."""

import numpy as np

LABEL = dict(
    version=2,
    policy_hz=50,
    delay_take=3,
    delay_return=10,
    zero_ticks=30,
    walk_ticks=70,
    time_per_s=0.22,
    window_eps=0.125,
    passive_tol=0.35,
    adjust_base_deg=9.0,
    movement_fraction=0.50,
    severity=["unsafe or refall", "landing", "lack of recovery", "continuous cost"],
    rollout="frozen controller pair after initial intervention",
)


def risk_count(a):
    return int(a.severe.any())


def mechanical(a):
    return dict(
        shock=float(a.z[:, :, 24:26].sum((1, 2)).max() * 0.001),
        body=float(a.base.max()),
        dq=float(a.dq.max()),
        power=float(a.power.max()),
        work=float(a.work.sum()),
        vib=float(np.percentile(a.shake, 95)),
        max_jump=float(a.jump.max()),
        first_jump=float(a.jump[0]),
    )


def loadcost(q):
    # Continuous penalties are evaluated only after severe-outcome comparison.
    return (
        0.12 * min(3.0, q["shock"] / 32.0)
        + 0.065 * min(3.0, q["dq"] / 25.0)
        + 0.05 * min(3.0, q["power"] / 2600.0)
        + 0.07 * min(3.0, q["vib"] / 1.8)
        + 0.04 * min(3.0, q["work"] / 650.0)
    )


def take_label(cont, now, later, tick):
    gain = cont["J"] - now["J"]
    # Physical rank strictly precedes a lower continuous cost. A missed
    # release can be a successful cushion but is never a definite rescue.
    if not now["controlled"]:
        return (
            (0.0 if cont["controlled"] else 0.28),
            (0.95 if cont["controlled"] else 0.12),
            gain,
            "no_control",
        )
    if now["rank"] > cont["rank"]:
        return 0.0, 1.5, gain, "sc_better"
    if cont["controlled"] and not cont["fallen"] and cont["moved"]:
        return 0.01, 0.85, gain, "sc_sufficient"
    delayed = min((later, tick), key=lambda x: (x["rank"], x["J"]))
    if delayed["rank"] < now["rank"]:
        return 0.10, 0.95, gain, "wait_safer"
    if delayed["rank"] == now["rank"] and delayed["J"] + 0.12 < now["J"]:
        return 0.32, 0.55, gain, "wait_cheaper"
    if now["rank"] < cont["rank"]:
        return 0.99, 2.4 if tick["rank"] > now["rank"] else 1.65, gain, "net_recovery"
    if not cont["fallen"]:
        return 0.04, 0.55, gain, "sc_tie"
    return float(np.clip(0.4 + gain * 1.5, 0.02, 0.98)), 0.55, gain, "cushion"


def qualify(q):
    return bool(q["zero"] and not q["fail"] and q["unstable"] == 0 and q["walk"] >= 3)


def window_labels(results):
    # Candidate plus future time points from exactly this SR prefix. The
    # delayed path is held in SR until the cut, then replays the locked SC.
    for r in results:
        if r["side"] != "back":
            continue
        t = r["tick"]
        age = r["episode_age"]
        q = r["now"]
        future = [
            v
            for v in results
            if v["side"] == "back"
            and v["origin"] == r["origin"]
            and v["tick"] >= t
            and v["tick"] - v["episode_age"] == t - age
        ]
        options = [
            v["now"]["J"] + 0.22 * v["episode_age"] * 0.02
            for v in future
            if qualify(v["now"])
        ]
        options.extend(
            v["later"]["J"] + 0.22 * v["episode_age"] * 0.02
            for v in future
            if qualify(v["later"])
        )
        J = q["J"] + 0.22 * age * 0.02
        best = min(options, default=None)
        r.update(
            qualified=qualify(q),
            elapsed_J=J,
            best_future=best,
            gain=r["later"]["J"] - q["J"],
        )
        if q["fail"] or q["unstable"]:
            y, wgt, why = 0.0, 2.2, "unsafe"
        elif not q["zero"]:
            y, wgt, why = 0.025, 0.9, "not_steady"
        elif q["walk"] < 3:
            y, wgt, why = 0.15, 0.65, "motion_deficit"
        elif J <= best + LABEL["window_eps"]:
            y, wgt, why = 0.98 if q["low"] else 0.9, 1.15, "near_optimal"
        else:
            y, wgt, why = 0.23 if J - best < 0.24 else 0.035, 0.72, "later_better"
        r.update(y=y, weight=wgt, why=why)
        assert y < 0.5 or qualify(q)


def take_test(roll, w, s, row):
    cont = roll(w, s, row, "sc")
    now = roll(w, s, row, "now")
    # Do not label late truncated continuations as unavoidable failures.
    late = row["tick"] + 505 > 1022 and now["n"] == 1022 - row["tick"]
    if (
        cont["controlled"]
        and not cont["fallen"]
        and cont["moved"]
        and not row["triggered"]
    ):
        # A delayed takeover cannot improve a clean unassisted SC. Two branches suffice.
        tick = wait = now
    else:
        tick = roll(w, s, row, "tick")

        wait = roll(w, s, row, "later")
        row.update(tick1=tick, tick3=wait)
    y, weight, gain, why = take_label(cont, now, wait, tick)
    if cont["controlled"] and not cont["fallen"] and cont["moved"]:
        # Preserve SC when already successful, including a safe return to walking.
        y = 0.01
        weight = 1.4 if row["triggered"] else 0.90
        why = "self_recovers"
    elif cont["fallen"] and not now["fallen"] and now["controlled"] and now["moved"]:
        # Keep genuine rescues after a release even when their kinematics resemble a stair impact.
        if y > 0.5:
            weight = max(2.6, weight)
    # As in the selected P4.1 stance correction, a missed parking criterion
    # alone is weak evidence for interrupting otherwise effective locomotion.
    if (
        not late
        and why == "net_recovery"
        and cont["reason"] == "end"
        and not cont["bad"]
        and not cont["fallen"]
        and cont["moved"]
        and not cont["controlled"]
        and not cont["stable"]
    ):
        y = 0.10
        weight = 0.60
        why = "stance_only"
    if late:
        weight *= 0.05
    row.update(
        y=y, weight=weight, gain=gain, why=why, cont=cont, now=now, censored=late
    )


def return_labels(rows):
    window_labels(rows)
    for row in rows:
        if row["side"] == "back" and row["y"] > 0.5 and not row["now"]["low"]:
            row.update(y=0.75, weight=0.85)
    return rows
