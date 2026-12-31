"""Train on local data or run one simulator-independent integration step."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

import sr
from gates import PairRisk, ReturnMLP, Risk, fit
from sc import Locomotion
from sc_train import Dynamics, SCTrainer
from sr_ppo import PPO


def run(args):
    adapter = importlib.import_module(args.adapter)
    if args.task == "sc":
        cfg = json.loads(Path(__file__).with_name("sc_config.json").read_text())
        learner = SCTrainer(
            Locomotion().to(args.device),
            Dynamics(cfg["algo"]["wm_hidden"]).to(args.device),
            cfg["algo"],
        )
        if args.start:
            data = torch.load(args.start, map_location=args.device, weights_only=True)
            learner.policy.load_state_dict(data["actor"])
            if "dynamics" in data:
                learner.world.load_state_dict(data["dynamics"])
                learner.value.load_state_dict(data["value"])
        for i in range(args.steps):
            batch = adapter.batch(learner.policy, i, args.device)
            if not i and not args.start:
                learner.policy.calibrate(batch["history"].flatten(0, 1))
            print(i, learner.update(batch, adapter.reward))
        return dict(
            actor=learner.policy.state_dict(),
            dynamics=learner.world.state_dict(),
            value=learner.value.state_dict(),
        )
    if args.task == "sr":
        if not args.start:
            raise ValueError("SR continuation requires --start")
        cfg = sr.settings()
        env, teacher, geometry = adapter.recovery(cfg, args.device)
        data = torch.load(args.start, map_location=args.device, weights_only=True)
        actor = sr.Band(cfg, geometry)
        actor.load_state_dict(data["actor"])
        learner = PPO(cfg, actor, teacher, args.device)
        learner.critic.load_state_dict(data["critic"])
        learner.logstd.data.copy_(data["logstd"])
        if "policy_opt" in data:
            learner.optpi.load_state_dict(data["policy_opt"])
            learner.optv.load_state_dict(data["value_opt"])
            learner.lr = data["learning_rate"]
        step = int(data.get("iteration", cfg["start_iteration"]))
        for i in range(step + 1, step + 1 + args.steps):
            learner.collect(env)
            print(i, learner.learn(i))
        return dict(
            actor=actor.state_dict(),
            critic=learner.critic.state_dict(),
            logstd=learner.logstd.detach(),
            policy_opt=learner.optpi.state_dict(),
            value_opt=learner.optv.state_dict(),
            learning_rate=learner.lr,
            iteration=i,
        )
    if not args.labels:
        raise ValueError("supply --labels")
    with np.load(args.labels, allow_pickle=False) as z:
        batch = tuple(torch.from_numpy(z[k]).float() for k in ("x", "y", "weight")) + (
            z["split"],
            z["uid"],
        )
    if args.task == "take":
        head = PairRisk(Risk(adapter.geometry()))
    else:
        head = ReturnMLP()
    if args.start:
        head.load_state_dict(
            torch.load(args.start, map_location="cpu", weights_only=True)["gate"]
        )
    elif args.task == "back":
        head.fit_normalizer(batch[0][batch[3] == "train"])
    net, hist, best = fit(args.task, batch, head, steps=args.steps)
    print(hist[best])
    return dict(gate=net.state_dict(), iteration=best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["sc", "sr", "take", "back"])
    ap.add_argument("--adapter", default="example")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--start", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.steps is None:
        args.steps = {"take": 112, "back": 90}.get(args.task, 1)
    if args.steps < 1 or args.out.exists():
        ap.error("use a positive step count and a new output path")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as fp:
        torch.save(weights, fp)
