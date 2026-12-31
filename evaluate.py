"""Paired held-out SC-only and dual-policy evaluation using public Go2 checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from go2 import Band, Locomotion, evaluate, geometry, load, model


def run(args):
    torch.set_num_threads(1)
    record = json.loads((args.run / "results.json").read_text())
    cfg = record["config"]
    m = model(args.surface, args.seed, args.level)
    sc = Locomotion()
    sc.load_state_dict(load(args.sc)["actor"])
    sr = Band(cfg, geometry(m))
    sr.load_state_dict(load(args.run / f"sr_{record['final_iteration']}.pt")["actor"])
    start = record["seed"] + 100000
    if max(start, args.seed) < min(start + record["prefixes"], args.seed + args.test):
        raise ValueError("test overlaps gate fit or calibration")
    rows = evaluate(m, dict(SC=sc.eval(), SR=sr.eval()), args.run, args.test, args.seed)
    with args.out.open("x") as f:
        json.dump(
            dict(surface=args.surface, level=args.level, seed=args.seed, tests=rows),
            f,
            indent=2,
            allow_nan=False,
        )
    for auto in [False, True]:
        group = [v for v in rows if v["auto"] == auto]
        print(
            "dual" if auto else "SC",
            len(group),
            {
                k: sum(row[k] for row in group)
                for k in ["severe", "timeout", "end_stable"]
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("sc", "run", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--surface", choices=("flat", "stairs", "mixed"), default="stairs")
    p.add_argument("--level", type=int, choices=range(8), default=0)
    p.add_argument("--seed", type=int, default=200000)
    p.add_argument("--test", type=int, default=4)
    run(p.parse_args())
