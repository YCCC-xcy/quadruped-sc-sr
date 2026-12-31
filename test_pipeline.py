"""Synthetic contract tests. No hardware, weights, private datasets or GPU required."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import sysid
from gates import ReturnMLP, Risk, fit
from geometry import Geometry
from labels import return_labels, take_label
from sc import Locomotion, widen
from sc_costs import block_signal, torque_cost
from sc_scan import scan_grids
from sc_train import Dynamics, SCTrainer
from sr import Band, settings
from sr_ppo import PPO
from stairs import random_stair, route
from switching import Switch
from terrain import mixed

CFG = json.loads(Path(__file__).with_name("sc_config.json").read_text())


class ToyBatch:
    """Only exercises the PPO transport contract."""

    def privileged(self):
        return torch.randn(8, 446)

    def advice(self, teacher):
        return torch.zeros(8, 12), torch.rand(8), None

    def step(self, a):
        end = torch.arange(8) == 3
        return -a.square().mean(1), end, torch.zeros_like(end), torch.where(end)[0]

    def reset_done(self, ids):
        pass


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)

    def test_sc(self):
        old = Locomotion(True)
        model = Locomotion()
        model.load_state_dict(widen(old.state_dict(), torch.Generator().manual_seed(2)))
        history = torch.randn(3, 8, 470)
        torch.testing.assert_close(
            old(history[0]), model(history[0]), atol=3e-6, rtol=1e-5
        )
        train = SCTrainer(model, Dynamics((64, 64)), CFG["algo"])
        batch = dict(
            history=history,
            scan=torch.randn(3, 8, 162),
            action=torch.randn(3, 8, 12),
            velocity=torch.randn(3, 8, 3),
            current_velocity=torch.randn(3, 8, 3),
            forces=torch.randn(3, 8, 4, 3),
            torque=torch.randn(3, 8, 12),
            failure=torch.zeros(3, 8),
            reset=torch.zeros(3, 8),
            next_frame=torch.randn(3, 8, 47),
        )
        before = model(history[0]).detach()
        log = train.update(
            batch, lambda h, a, n, v, f, tau: v[:, 0] - 0.02 * a.square().mean(-1)
        )
        self.assertTrue(all(np.isfinite(list(log.values()))))
        self.assertFalse(torch.equal(before, model(history[0])))

    def test_sr(self):
        cfg = dict(settings(), num_envs=8, horizon=4, epochs=1, minibatches=2)
        policy = Band(cfg, Geometry.synthetic())
        agent = PPO(cfg, policy, None)
        before = policy.net[0].weight.detach().clone()
        fast = policy.fast.weight.detach().clone()
        agent.collect(ToyBatch())
        result = agent.learn(10001)
        self.assertAlmostEqual(result["lr_low"] / result["lr_fast"], 0.5)
        self.assertTrue(torch.equal(policy.net[0].weight, before))
        self.assertFalse(torch.equal(policy.fast.weight, fast))

    def test_dual_fit(self):
        for name, head, d in [
            ("take", Risk(Geometry.synthetic()), 423),
            ("back", ReturnMLP(), 420),
        ]:
            split = np.array(["train"] * 24 + ["cal"] * 8)
            uid = np.array([str(j // 2) for j in range(32)])
            batch = (torch.randn(32, d), torch.rand(32), torch.ones(32), split, uid)
            fitted, history, step = fit(name, batch, head, steps=4)
            self.assertEqual(len(history), 5)
            self.assertTrue(torch.isfinite(fitted(batch[0])).all())
            uid[-1] = uid[0]
            with self.assertRaises(ValueError):
                fit(name, batch, head, steps=1)

    def test_labels(self):
        now = dict(controlled=True, fallen=False, moved=True, J=0.1, rank=0)
        fail = dict(controlled=False, fallen=True, moved=False, J=0.0, rank=32)
        self.assertGreater(take_label(fail, now, fail, fail)[0], 0.5)
        q = dict(zero=True, fail=False, unstable=0, walk=4, J=0.4, low=True)
        row = dict(side="back", origin="one", tick=36, episode_age=32, now=q, later=q)
        self.assertGreater(return_labels([row])[0]["y"], 0.5)

    def test_switch(self):
        s = Switch()
        self.assertEqual(
            [s.tick(1, 0, False) for _ in range(3)], ["walk", "walk", "take"]
        )
        self.assertEqual(
            [s.tick(0, 1, True) for _ in range(14)], ["recover"] * 13 + ["return"]
        )
        for _ in range(28):
            self.assertEqual(s.tick(0, 0, False), "hold")
        self.assertEqual(s.tick(0, 0, True), "hold")
        self.assertEqual(s.tick(0, 0, False), "walk")

    def test_geometry(self):
        self.assertEqual(mixed(10, 3).key, mixed(10, 3).key)
        for family in ["front", "side", "axial"]:
            route(random_stair(3), family, 0.0, 3)
        self.assertEqual(
            scan_grids(SimpleNamespace(**CFG["terrain"]), "cpu")[0].shape, (162, 2)
        )

    def test_costs(self):
        r = SimpleNamespace(**CFG["reward"])
        goal = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        yaw = torch.zeros(2)
        f = torch.zeros(2, 4, 3)
        f[:, 0, 0] = -60
        val, _, _ = block_signal(
            goal, goal, yaw, goal * torch.tensor([[0.0], [0.75]]), yaw, f, r
        )
        torch.testing.assert_close(val, torch.tensor([1.0, 0.0]))
        t = torch.tensor([51.0, 60.0], requires_grad=True)
        penalty = torque_cost(t, torch.full_like(t, 55.0), r)
        self.assertGreater(penalty[1], penalty[0])
        penalty.sum().backward()
        self.assertTrue((t.grad > 0).all())

    def test_sysid(self):
        out = sysid.fit([sysid.synthetic(0.85)])
        self.assertEqual(out["delay_ms"], 3)
        np.testing.assert_allclose(out["J_b_c"], [0.052, 0.16, 0.45], atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
