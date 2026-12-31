"""Fork protocol. The caller supplies snapshot, controller and trace adapters."""

import json
import math

import numpy as np

from labels import LABEL, loadcost, mechanical

ZERO = np.zeros(3)
GOALS = np.array([[0.45, 0, 0], [-0.45, 0, 0], [0, 0.45, 0], [0, -0.45, 0]])


def yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def first(a, default=-1):
    q = np.flatnonzero(a)
    return int(q[0]) if len(q) else default


def streak(mask):
    i = np.arange(1, len(mask) + 1)
    return i - np.maximum.accumulate(np.where(mask, 0, i))


def motion(a, start, goal, n=70):
    if start < 0 or start + n > a.n:
        return 0.0, 0.0, False
    q = a.q[start - 1] if start else a.first
    ang = yaw(q[3:7])
    dx, dy = goal[:2]
    v = math.hypot(dx, dy)
    s, co = math.sin(ang), math.cos(ang)
    if not v:
        return 0.0, 0.0, False
    direction = np.array([co * dx - s * dy, s * dx + co * dy]) / v
    projected = float((a.q[start + n - 1, :2] - q[:2]) @ direction)
    ref = float(np.linalg.norm(a.controls[start : start + n, :2], axis=1).sum() * 0.02)
    return (
        projected,
        ref,
        bool(
            ref > 0.2
            and projected >= 0.5 * ref
            and not a.severe[start : start + n].any()
            and not a.sr[start : start + n].any()
        ),
    )


def take_roll(w, s, row, action):
    c = w.restore(s)
    k = row["tick"]
    seg = row["segment"]
    if action == "sc":
        c.mux.mode = "sc"
    a = w.log(510)
    again = row["new_at"]
    finished_return = row["returned"]
    for j in range(min(505, 1022 - k)):
        i = k + j
        if not finished_return and i < w.p + 20:
            cmd, seg = w.pre(i, seg)
        elif again <= i < again + 70:
            cmd = GOALS[w.post]
        else:
            cmd = ZERO
        # Zero while SR is active; reissue exactly the same new demand only after neutral.
        if c.mux.status == "SR":
            cmd = ZERO
        d = "auto"
        if action == "now" and j == 0:
            d = "take"
        if action == "later":
            if j < LABEL["delay_take"]:
                d = "stay"
            elif j == LABEL["delay_take"]:
                d = "take"
        if action == "tick" and j <= 1:
            d = "stay" if j == 0 else "take"
        if action == "one" and j == 0:
            d = "stay"
        if not a.step(c, cmd, d):
            break
        if a.meta[j, 1]:
            again = i + 30
            finished_return = True
        if j >= 74 and i >= again + 139 and c.mux.status == "SC":
            break
    a.reduce()
    t = first(a.take)
    b = first(a.back)
    if action in ("now", "later") and a.n >= 5:
        assert t == (0 if action == "now" else LABEL["delay_take"])
    if action == "tick" and a.n >= 2:
        assert t == 1
    if action == "sc":
        assert t < 0
    # Physical recovery and possession of the task are independent.
    stable = streak(a.stable)
    st = first(stable >= 25)
    upright = (
        (a.tilt < 25)
        & (a.height > 0.31)
        & (a.base <= 5)
        & (a.feet >= 3)
        & (a.speed < 0.25)
    )
    can_hold = bool(a.n >= 25 and upright[-15:].sum() >= 12 and a.reason != "invalid")
    fail = first(a.severe)
    rerise = first(streak(upright[fail + 1 :]) >= 10) if fail >= 0 else -1
    refall = bool(rerise >= 0 and a.severe[fail + rerise + 2 :].any())
    bad = bool(
        a.reason == "invalid"
        or refall
        or (not can_hold and (a.tilt[-1] > 40 or a.base[-1] > 5))
    )
    stop = bool(stable[-1] >= 12)
    unreturned = bool(a.sr[-1])
    q = mechanical(a)
    # Passive travel through impact is excluded. Penalise only later drift outside a tolerance.
    settle = first(
        streak(
            (a.speed < 0.32)
            & (abs(a.v[:, 2]) < 0.25)
            & (np.linalg.norm(a.v[:, 3:6], axis=1) < 1.5)
        )
        >= 5
    )
    drift = float(np.linalg.norm(a.q[-1, :2] - a.q[settle, :2])) if settle >= 0 else 0.0
    place = max(0.0, drift - LABEL["passive_tol"]) ** 2
    switch = float(a.jump[t]) if t >= 0 else 0.0
    rate = (
        loadcost(q)
        + 0.06 * switch / 35.0
        + 0.16 * int(t >= 0)
        + 0.055 * min(1.0, place)
    )
    finish = (st if st >= 0 else a.n) * 0.02
    score = (
        rate
        + 0.07 * finish
        + 0.25 * unreturned
        + 0.18 * (not stop)
        + 0.45 * (not can_hold)
    )
    # Both safe with no impact: don't engage a recovery policy for a normal gait.
    start = max(0, again - k)
    duration = min(70, again + 70 - k - start)
    progress, ref, moved = (
        motion(a, start, GOALS[w.post], duration)
        if duration >= 25
        else (0.0, 0.0, False)
    )
    if duration < 25:
        moved = not unreturned
    controlled = bool(
        can_hold
        and not unreturned
        and a.reason == "end"
        and not refall
        and a.take.sum() <= 1
    )
    score += 0.5 * (not moved) + 0.25 * max(0.0, 1 - progress / max(0.15, ref)) * (
        duration >= 25
    )
    rank = (
        32 * int(bad or a.take.sum() > 1)
        + 16 * int(fail >= 0)
        + 8 * int(not controlled)
        + 4 * int(not moved)
        + int(not stop)
    )
    return dict(
        bad=bad,
        fallen=fail >= 0,
        repeat=refall,
        held=can_hold,
        stable=stop,
        physical_at=st,
        switch=switch,
        take=t,
        back=b,
        unreturned=unreturned,
        controlled=controlled,
        moved=moved,
        progress=progress,
        n=a.n,
        reason=a.reason,
        J=score,
        rank=rank,
        drift=drift,
        place=place,
        **q,
    )


def release(w, s, delay):
    c = w.restore(s)
    a = w.log(116)
    invalid = dict(
        rank=9,
        J=8.0,
        fail=True,
        delay=delay,
        zero=False,
        low=False,
        walk=0,
        unstable=4,
        reason="short",
    )
    for _ in range(delay):
        if not a.step(c, ZERO, "stay"):
            return invalid
    if not a.step(c, ZERO, "return"):
        return invalid
    assert c.last_choice == "handover" and c.mux.zero
    for _ in range(1, 30):
        if not a.step(c, ZERO):
            return invalid
    snap = None
    if not a.meta[: a.n, 0].any() and c.mux.status == "SC" and not c.mux.zero:
        snap = w.capture(
            c,
            terrain_id=w.identity,
            commands=np.zeros((70, 3)),
            forces=w.wave[w.r.count : w.p + 16],
        )
    for _ in range(70):
        if not a.step(c, ZERO):
            break
    a.reduce()
    q = mechanical(a)
    early = bool(a.take.any() or a.reason != "end")
    danger = bool(a.severe.any() or early)
    physical = bool((streak(a.stable[delay:])[:75] >= 25).any())
    zero = bool(physical and not danger)
    jump = float(a.jump[delay])
    adjust = float(
        a.jump[delay : delay + 30].mean() / 8
        + jump / 45.0
        + a.speed[delay : delay + 30].max() / 0.75
    )
    low = bool(zero and jump < 25.0 and adjust < 1.5)
    loss = []
    ok = []
    unsafe = []
    delta = []
    sustained = []
    slow = []
    late = []
    braked = []
    for j, goal in enumerate(GOALS):
        if snap is None or danger:
            loss.append(2.0)
            ok.append(False)
            unsafe.append(True)
            delta.append(0.0)
            continue
        cc = w.restore(snap)
        g = w.log(180)
        # Same initial command as P4. Hold for a total 2.2 s; do not use any new direction/context at gate inference.
        steps = 110 if w.r.count + 180 <= 1023 else 70
        for tick in range(steps):
            if not g.step(cc, goal) or g.meta[g.n - 1, 0]:
                break
        if (
            steps == 110
            and g.n == steps
            and g.reason == "end"
            and not g.meta[: g.n, 0].any()
        ):
            for _ in range(70):
                if not g.step(cc, ZERO) or g.meta[g.n - 1, 0]:
                    break
        if g.n < 1:
            return invalid
        g.reduce()
        dx, ref, good = motion(g, 0, goal)
        bad = bool(g.n < 70 or g.severe[:70].any() or g.take[:70].any())
        heading = yaw(g.first[3:7])
        co = math.cos(heading)
        si = math.sin(heading)
        axis = np.array([[co, -si], [si, co]]) @ np.asarray(goal[:2]) / 0.45
        path = (g.q[:25, :2] - g.first[:2]) @ axis
        reverse = max(0.0, float(-path.min()))
        err = float(
            np.mean(
                abs(g.v[:25, :2] @ axis - np.linalg.norm(g.controls[:25, :2], axis=1))
            )
        )
        loss.append(
            float(
                min(
                    2.0,
                    max(0.0, 1.0 - dx / max(0.2, ref))
                    + 0.12 * err / 0.45
                    + 0.14 * reverse / 0.1,
                )
            )
        )
        ok.append(good and not bad)
        unsafe.append(bad)
        delta.append(dx)
        if steps == 110:
            # Only score additional movement after the original 70 command ticks.
            continuation = bool(
                g.n >= 110
                and not bad
                and not g.severe[70:110].any()
                and not g.take[70:110].any()
            )
            d2 = float((g.q[109, :2] - g.q[69, :2]) @ axis) if continuation else 0.0
            expected = (
                float(np.linalg.norm(g.controls[70:110, :2], axis=1).sum() * 0.02)
                if continuation
                else 0.36
            )
            sustained.append(continuation and d2 >= 0.5 * max(0.2, expected))
            slow.append(min(2.0, max(0.0, 1.0 - d2 / max(0.2, expected))))
            late.append(
                bool(
                    not bad and (g.severe[70:].any() or g.take[70:].any() or g.n < 180)
                )
            )
            braked.append(
                bool(
                    continuation
                    and g.n == 180
                    and not late[-1]
                    and g.stable[-25:].all()
                )
            )
    unstable = sum(unsafe)
    base_move = (
        0.55 * np.mean(loss)
        + 0.35 * max(loss)
        + 0.16 * (4 - sum(ok))
        + 0.52 * (not zero)
    )
    tail = (
        (
            0.28 * float(np.mean(slow))
            + 0.20 * (4 - sum(sustained)) / 4.0
            + 0.14 * (4 - sum(braked)) / 4.0
            + 0.15 * sum(late)
        )
        if sustained
        else 0.0
    )
    adj = 0.31 * adjust + 0.3 * loadcost(q)
    clock = LABEL["time_per_s"] * delay * 0.02
    return dict(
        delay=delay,
        rank=8 * int(danger) + unstable,
        J=adj + base_move + tail + clock,
        adjust=adj,
        move=base_move,
        time=clock,
        extra=tail,
        extended_dirs=len(sustained),
        sustained=sum(sustained),
        braked=sum(braked),
        late=sum(late),
        fail=danger,
        early=early,
        zero=zero,
        physical=physical,
        low=low,
        walk=sum(ok),
        progress=delta,
        unstable=unstable,
        jump=jump,
        reason=a.reason,
        **q,
    )


def check(w, s, row):
    age = json.loads(str(s["meta"]))["mux"]["age"]
    assert 260 <= age <= 5980
    later = min(10, max(0, (5980 - int(age)) // 20))
    now = release(w, s, 0)
    row.update(
        now=now,
        later=release(w, s, later) if later else now,
        episode_age=(age + 20) // 20,
    )
