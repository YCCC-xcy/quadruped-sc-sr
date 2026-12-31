"""Load only tensors and normalization state. Runtime geometry stays with the operator."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gates import PairRisk, ReturnMLP, Risk
from geometry import Geometry
from sc import Locomotion
from sr import Band, settings


def models(g):
    return {
        "sc": Locomotion(),
        "sr": Band(settings(), g),
        "take": PairRisk(Risk(g)),
        "back": ReturnMLP(),
    }


def permitted(net):
    return set(dict(net.named_parameters())) | {
        k
        for k in net.state_dict()
        if k.startswith("normalizer.") or k in ("center", "div", "spread")
    }


def restore(net, path):
    values = torch.load(path, map_location="cpu", weights_only=True)
    if set(values) != permitted(net):
        raise ValueError("incomplete or unexpected tensors")
    net.load_state_dict({**net.state_dict(), **values}, strict=True)
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--variant", choices=("baseline", "adapted"), default="adapted")
    a = p.parse_args()
    print("Tensor check only. Synthetic geometry. Not a deployable controller.")
    for (name, net), n in zip(
        models(Geometry.synthetic()).items(), [470, 420, 423, 420], strict=True
    ):
        stem = name if name in ("sc", "sr") else a.variant + "_" + name
        restore(net, a.folder / (stem + ".pt"))
        with torch.no_grad():
            y = net(torch.zeros((2, n)))
        if not torch.isfinite(y).all():
            raise ValueError(name)
        print(name, n, tuple(y.shape))
