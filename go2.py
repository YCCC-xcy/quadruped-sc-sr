"""Train recovery, fork matched states, fit two gates and evaluate on unseen Go2 starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gates import PairRisk, ReturnMLP, Risk, fit
from go2_env import RecoveryEnv, Robot, geometry, model, tensor
from labels import return_labels, take_label
from sc import Locomotion
from sr import Band, settings
from sr_ppo import PPO
from switching import Switch

ZERO = np.zeros(3)
DIRS = np.array([[0.45, 0, 0], [-0.45, 0, 0], [0, 0.45, 0], [0, -0.45, 0]])


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def advance(robot, policies, mode, cmd):
    x, h = robot.inputs(cmd)
    a = policies[mode]((x if mode == "SC" else h)[None])[0].numpy()
    old = robot.target.copy()
    robot.step(a, mode == "SR", cmd)
    return float(np.max(abs(robot.target - old)))


def episode(m, seed):
    rng = np.random.default_rng(seed)
    r = Robot(m)
    for _ in range(25):
        r.step(ZERO.repeat(4), False, ZERO)
    r.d.qvel[1] += rng.choice([-1, 1]) * rng.uniform(0, 2.8)
    r.d.qvel[3] += rng.uniform(-4, 4)
    return r


def upright(r):
    return -r.gravity[2] > 0.8 and r.d.qpos[2] > 0.18 and r.meas[9] < 5


def takeover(start, policies, delay):
    """Paired 1.4 s short-horizon proxy. SC-only or SC until intervention, then SR."""
    r = start.fork()
    fallen = False
    score = 0.0
    for j in range(70):
        active = j >= delay
        jump = advance(
            r, policies, "SR" if active else "SC", ZERO if active else DIRS[0]
        )
        fallen |= bool(r.meas[9] > 5 or -r.gravity[2] < 0.5)
        score += 0.002 * jump + 0.000001 * r.meas[11] + 0.01 * (not upright(r))
    held = bool(upright(r))
    moved = held and (delay < 70 or r.d.qpos[0] - start.d.qpos[0] > 0.15)
    return dict(
        controlled=held,
        fallen=fallen,
        moved=moved,
        rank=4 * int(not held) + 2 * int(fallen) + int(not moved),
        J=score,
    )


def handback(start, policies, delay):
    r = start.fork()
    for _ in range(delay):
        advance(r, policies, "SR", ZERO)
    adjustment = 0.0
    for _ in range(30):
        adjustment += advance(r, policies, "SC", ZERO)
    stable = bool(r.stable())
    success = unsafe = 0
    movement = 0.0
    for cmd in DIRS:
        b = r.fork()
        c, s = np.cos(b.yaw), np.sin(b.yaw)
        direction = np.array([[c, -s], [s, c]]) @ cmd[:2] / 0.45
        loss = False
        for _ in range(70):
            advance(b, policies, "SC", cmd)
            loss |= not upright(b)
        displacement = (b.d.qpos[:2] - r.d.qpos[:2]) @ direction
        movement += float(np.clip(1 - displacement / 0.63, 0, 2)) / 4
        for _ in range(30):
            advance(b, policies, "SC", ZERO)
            loss |= not upright(b)
        success += int(not loss and displacement >= 0.315 and b.stable())
        unsafe += int(loss)
    return dict(
        zero=stable,
        fail=not upright(r),
        unstable=unsafe,
        walk=success,
        low=adjustment < 2.0,
        J=0.1 * adjustment + movement + 0.22 * 0.02 * delay,
    )


def generate(m, policies, count, seed, path):
    """Splits are assigned at the parent level. Never select cuts using the old gates."""
    rows = {"take": [], "back": []}
    for i in range(count):
        uid = f"prefix-{seed + i}"
        split = "cal" if i % 4 == 0 else "train"
        r = episode(m, seed + i)
        for _ in range(i % 10 + 1):
            advance(r, policies, "SC", DIRS[0])
        _, h = r.inputs(DIRS[0])
        y, w, _, why = take_label(*(takeover(r, policies, d) for d in (70, 0, 3, 1)))
        rows["take"].append((np.r_[h.numpy(), DIRS[0]], y, w, split, uid))
        candidates = []
        for tick in range(1, 61):
            advance(r, policies, "SR", ZERO)
            if tick in (14, 60):
                candidates.append(
                    dict(
                        side="back",
                        origin=uid,
                        tick=tick,
                        episode_age=tick,
                        now=handback(r, policies, 0),
                        later=handback(r, policies, 10),
                        x=r.h.flatten(),
                    )
                )
        for v in return_labels(candidates):
            rows["back"].append((v["x"], v["y"], v["weight"], split, uid))
        print("prefix", uid, split, why, flush=True)
    for side, items in rows.items():
        x, y, w, split, uid = map(np.asarray, zip(*items))
        np.savez_compressed(
            path / (side + ".npz"),
            x=x.astype("f"),
            y=y.astype("f"),
            weight=w.astype("f"),
            split=split,
            uid=uid,
        )


def train_gates(m, path, steps):
    result = {}
    for name in ["take", "back"]:
        with np.load(path / (name + ".npz"), allow_pickle=False) as d:
            x, y, w = map(tensor, (d["x"], d["y"], d["weight"]))
            uid, split = d["uid"], d["split"]
        ref = PairRisk(Risk(geometry(m))) if name == "take" else ReturnMLP()
        if name == "back":
            ref.fit_normalizer(x[split == "train"])
        net, history, best = fit(
            name, (x, y, w, split, uid), ref, steps=steps, cold=True
        )
        torch.save(dict(gate=net.state_dict(), iteration=best), path / (name + ".pt"))
        counts = {p: int((y[split == p] > 0.5).sum()) for p in ["train", "cal"]}
        result[name] = dict(
            positive=counts, total=len(x), cal_bce=history[best]["cal_loss"], best=best
        )
        if any(not 0 < counts[p] < int((split == p).sum()) for p in counts):
            print("WARNING: single-class split, plumbing check only:", name, counts)
    return result


@torch.no_grad()
def evaluate(m, policies, path, count, seed):
    take = PairRisk(Risk(geometry(m)))
    back = ReturnMLP()
    for gate, name in [(take, "take"), (back, "back")]:
        gate.load_state_dict(load(path / (name + ".pt"))["gate"])
        gate.eval()
    trials = []
    for i in range(count):
        initial = episode(m, seed + i)
        for auto in (False, True):
            r = initial.fork()
            sw = Switch()
            events = []
            restart = None
            timed_out = False
            severe = False
            distance = 0.0
            for j in range(450):
                if restart is None:
                    cmd = DIRS[0] if j < 70 else ZERO
                else:
                    cmd = DIRS[i % 4] if restart <= j < restart + 70 else ZERO
                _, h = r.inputs(cmd)
                status = (
                    sw.tick(
                        float(take(torch.cat([h, tensor(cmd)])[None])),
                        float(back(h[None])),
                        not cmd.any(),
                    )
                    if auto
                    else "walk"
                )
                if status in ("take", "return", "timeout"):
                    events.append([j, status])
                if status == "timeout":
                    timed_out = True
                    break
                if status == "return":
                    restart = j + 30
                    distance = 0.0
                if sw.owner == "SR" or status == "hold":
                    cmd = ZERO
                xy = r.d.qpos[:2].copy()
                c, s = np.cos(r.yaw), np.sin(r.yaw)
                advance(r, policies, sw.owner, cmd)
                distance += float(
                    (r.d.qpos[:2] - xy) @ (np.array([[c, -s], [s, c]]) @ cmd[:2] / 0.45)
                )
                severe |= bool(r.meas[9] > 5 or -r.gravity[2] < 0.5)
                if sw.owner == "SC" and j >= (restart or 0) + 139:
                    break
            trials.append(
                dict(
                    seed=seed + i,
                    auto=auto,
                    events=events,
                    timeout=timed_out,
                    severe=severe,
                    progress_m=distance,
                    end_stable=bool(r.stable()),
                    ticks=j + 1,
                )
            )
    return trials


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if min(args.updates, args.test, args.fit_steps, args.envs) < 1 or args.prefixes < 4:
        raise ValueError("insufficient batch")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    m = model(args.surface, args.seed, args.level)
    cfg = dict(
        settings(),
        num_envs=args.envs,
        teacher_origin=0,
        seed=args.seed,
        level=args.level,
        surface=args.surface,
        train_encoder=True,
        low_at=0.19,
        taper=0.06,
    )
    sc = Locomotion()
    sc.load_state_dict(load(args.sc)["actor"])
    sc.eval().requires_grad_(False)
    recovery = Band(cfg, geometry(m))
    env = RecoveryEnv(cfg, args.seed)
    agent = PPO(cfg, recovery, sc)
    start = 0
    if args.resume:
        cp = load(args.resume)
        recovery.load_state_dict(cp["actor"])
        agent.critic.load_state_dict(cp["critic"])
        agent.logstd.data.copy_(cp["logstd"])
        agent.optpi.load_state_dict(cp["policy_opt"])
        agent.optv.load_state_dict(cp["value_opt"])
        agent.lr = cp["learning_rate"]
        agent.anchor_w, agent.anchor_b = cp["anchors"]
        start = cp["iteration"]
    for i in range(start + 1, start + args.updates + 1):
        agent.collect(env)
        metrics = agent.learn(i)
        print(i, "PPO", metrics["actor_loss"], metrics["critic_loss"], flush=True)
        if i % 250 == 0 or i == start + args.updates:
            torch.save(
                dict(
                    actor=recovery.state_dict(),
                    critic=agent.critic.state_dict(),
                    logstd=agent.logstd.detach(),
                    iteration=i,
                    anchors=(agent.anchor_w, agent.anchor_b),
                    policy_opt=agent.optpi.state_dict(),
                    value_opt=agent.optv.state_dict(),
                    learning_rate=agent.lr,
                ),
                out / f"sr_{i}.pt",
            )
    agent.hook.remove()
    policies = {"SC": sc, "SR": recovery.eval().requires_grad_(False)}
    generate(m, policies, args.prefixes, args.seed + 100000, out)
    metrics = train_gates(m, out, args.fit_steps)
    test_model = model(args.surface, args.seed + 1, args.level)
    tests = evaluate(
        test_model, policies, out, args.test, args.seed + 100000 + args.prefixes
    )
    (out / "results.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                layout_test_seed=args.seed + 1,
                updates=args.updates,
                final_iteration=i,
                prefixes=args.prefixes,
                fit_steps=args.fit_steps,
                config=cfg,
                metrics=metrics,
                tests=tests,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    print(metrics, "paired test runs", len(tests))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sc", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--surface", choices=("flat", "stairs", "mixed"), default="flat")
    p.add_argument("--level", type=int, choices=range(8), default=1)
    p.add_argument("--resume", type=Path)
    for k, v in [
        ("updates", 1),
        ("prefixes", 4),
        ("test", 1),
        ("fit-steps", 4),
        ("envs", 4),
        ("seed", 42),
    ]:
        p.add_argument("--" + k, type=int, default=v)
    main(p.parse_args())
