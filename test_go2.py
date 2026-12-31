"""Public asset tests. Run after tools/fetch_go2.py."""

import unittest

import numpy as np

from go2 import DIRS
from go2_env import Robot, model


class Physics(unittest.TestCase):
    def test_branch(self):
        for surface in ("flat", "mixed", "stairs"):
            robot = Robot(model(surface, 42, 1))
            for _ in range(25):
                robot.step(np.zeros(12), False, DIRS[0])
            fork = robot.fork()
            for _ in range(5):
                for r in (robot, fork):
                    r.step(np.zeros(12), False, DIRS[0])
            np.testing.assert_array_equal(robot.d.qpos, fork.d.qpos)
            np.testing.assert_array_equal(robot.h, fork.h)
            q = robot.d.qpos.copy()
            fork.step(np.ones(12), True, DIRS[2])
            self.assertFalse(np.array_equal(robot.d.qpos, fork.d.qpos))
            np.testing.assert_array_equal(robot.d.qpos, q)
            self.assertTrue(np.isfinite(fork.h).all())
            self.assertEqual([len(x) for x in robot.inputs(DIRS[0])], [470, 420])


if __name__ == "__main__":
    unittest.main()
