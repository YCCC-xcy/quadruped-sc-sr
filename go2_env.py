"""CPU MuJoCo bridge for SC/SR cross-policy experiments, no hardware interface."""

import copy
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

import sr_reward
from geometry import Geometry

XML = (
    Path(__file__).resolve().parent
    / "supermimic/src/assets/robots/go2/xmls/go2_reference.xml"
)
LEGS = ("FL", "FR", "RL", "RR")
Q0 = np.array([q for leg in LEGS for q in (0.1 if leg[1] == "L" else -0.1, 0.9, -1.8)])
SCALE = np.tile([0.25, 0.5, 0.5], 4)
RES = np.tile([0.5, 0.65, 0.65], 4)
LIMIT = np.tile([23.7, 23.7, 45.43], 4)
KP = np.tile([20.0, 20.0, 40.0], 4)
KD = np.tile([1.0, 1.0, 2.0], 4)


def model(surface="flat", seed=0, level=1):
    # Compile the pinned public collision model. Visual meshes are unnecessary here.
    import xml.etree.ElementTree as ET

    root = ET.parse(XML).getroot()
    for p in root.iter():
        for child in list(p):
            if child.tag == "mesh" or "mesh" in child.attrib:
                p.remove(child)
    world = root.find("worldbody")
    ET.SubElement(world, "geom", type="plane", size="0 0 .1", friction="1 .005 .0001")
    if surface != "flat":
        from stairs import random_stair
        from terrain import mixed, stair

        scene = (
            stair(random_stair(seed, level))
            if surface == "stairs"
            else mixed(seed, level, relief="local")
        )
        offset = 0.27 if surface == "stairs" else 0.27 - scene.extent[0]
        assets = root.find("asset")
        for i, tile in enumerate(scene.tiles):
            label = f"patch_{i}"
            points = " ".join(str(d) for xyz in tile.vertices(-0.01) for d in xyz)
            ET.SubElement(assets, "mesh", name=label, vertex=points)
            ET.SubElement(
                world,
                "geom",
                type="mesh",
                mesh=label,
                pos=f"{tile.x + offset} {tile.y} 0",
                friction=f"{tile.mu} .005 .0001",
            )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.timestep = 0.002
    return m


def geometry(m=None):
    if m is None:
        m = model()
    rows = []
    for leg in LEGS:
        foot = m.geom(leg + "_foot_collision")
        rows.append(
            [
                *m.body(leg + "_hip").pos,
                m.body(leg + "_thigh").pos[1],
                m.body(leg + "_calf").pos[2],
                0.0,
                foot.pos[0],
                foot.pos[2],
                foot.size[0],
            ]
        )
    return Geometry(
        *(
            torch.tensor(v, dtype=torch.float32)
            for v in (np.array(rows).T, Q0, SCALE, *m.jnt_range[1:].T, LIMIT / KP)
        )
    )


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


class Robot:
    def __init__(self, m):
        self.m = m
        self.foot = {m.geom(k + "_foot_collision").id: i for i, k in enumerate(LEGS)}
        self.d = mj.MjData(m)
        self.reset()

    def fork(self):
        other = copy.copy(self)
        other.d = copy.copy(self.d)
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray):
                setattr(other, k, v.copy())
        return other

    def reset(self, angle=0.0, lateral=0.0):
        d = self.d
        mj.mj_resetData(self.m, d)
        d.qpos[:3] = [0.0, 0.0, 0.31 if abs(angle) < 0.45 else 0.42]
        d.qpos[3:7] = [np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0]
        d.qpos[7:] = Q0
        d.qvel[1] = lateral
        self.target = Q0.copy()
        self.tau = np.zeros(12)
        self.meas = np.zeros(27)
        self.loads = np.zeros(4)
        self.cmd = np.zeros(3)
        self.update()
        self.h = np.tile(self.frame(), (10, 1))
        self.yaws = np.full(10, self.yaw)
        self.cmds = np.zeros((10, 3))

    def update(self):
        mj.mj_forward(self.m, self.d)
        r = self.d.xmat[1].reshape(3, 3)
        self.yaw = np.arctan2(r[1, 0], r[0, 0])
        self.gravity = -r[2].copy()

    def frame(self):
        return np.r_[
            self.d.qvel[3:6],
            self.gravity,
            self.d.qpos[7:] - Q0,
            self.d.qvel[6:],
            (self.target - Q0) / SCALE,
        ]

    def inputs(self, cmd):
        commands = self.cmds.copy()
        commands[-1] = cmd
        sc = np.c_[
            self.h[:, :6],
            commands,
            self.h[:, 6:],
            np.sin(-self.yaws),
            np.cos(-self.yaws),
        ]
        return tensor(sc.flatten()), tensor(self.h.flatten())

    def step(self, a, recover, cmd):
        d = self.d
        goal = d.qpos[7:] + RES * np.clip(a, -2, 2) if recover else Q0 + SCALE * a
        self.target = np.clip(goal, *self.m.jnt_range[1:].T)
        self.cmds[-1] = cmd
        z = self.meas
        z.fill(0)
        self.loads.fill(0)
        force = np.empty(6)
        for _ in range(10):
            u = np.clip(
                KP * (self.target - d.qpos[7:]) - KD * d.qvel[6:], -LIMIT, LIMIT
            )
            dtau = abs(u - self.tau)
            self.tau = u
            d.qfrc_applied[6:] = u
            mj.mj_step(self.m, d)
            total = 0.0
            for j, c in enumerate(d.contact):
                if (
                    self.m.geom_bodyid[c.geom1] != 0
                    and self.m.geom_bodyid[c.geom2] != 0
                ):
                    continue
                mj.mj_contactForce(self.m, d, j, force)
                leg = c.geom2 if self.m.geom_bodyid[c.geom1] == 0 else c.geom1
                total += force[0]
                if leg in self.foot:
                    k = self.foot[leg]
                    self.loads[k] = max(self.loads[k], force[0])
                else:
                    z[8] = max(z[8], force[0])
                    if self.m.geom_bodyid[leg] == 1:
                        z[9] = max(z[9], force[0])
            z[21] = max(z[21], total)
            z[10] = max(z[10], z[8])
            power = abs(u * d.qvel[6:]).sum()
            z[11] = max(z[11], power)
            z[12] += power * 0.002
            z[15] = z[16] = max(z[16], dtau.max())
            z[17] += dtau.mean() / 10
            z[18] = max(z[18], abs(d.qvel[6:]).max())
            z[19] = max(z[19], np.linalg.norm(d.qvel[3:6]))
            z[20] = max(
                z[20],
                abs(d.qpos[7:] - np.clip(d.qpos[7:], *self.m.jnt_range[1:].T)).max(),
            )
            z[22] = max(z[22], abs(d.qvel[2]))
        self.update()
        self.h = np.vstack([self.h[1:], self.frame()])
        self.yaws = np.r_[self.yaws[1:], self.yaw]
        self.cmds = np.vstack([self.cmds[1:], cmd])

    def stable(self):
        return (
            -self.gravity[2] > 0.9
            and self.d.qpos[2] > 0.20
            and (self.loads > 2).sum() >= 3
            and np.linalg.norm(self.d.qvel[:3]) < 0.3
            and np.linalg.norm(self.d.qvel[3:6]) < 1.2
            and self.meas[8] < 5
        )


class RecoveryEnv:
    """Reference vector transport. CPU loops favour inspectability over throughput."""

    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        n = cfg["num_envs"]
        m = model(cfg["surface"], seed, cfg["level"])
        self.robots = [Robot(m) for _ in range(n)]
        self.env = SimpleNamespace()
        self.q0 = tensor(Q0)
        self.ref = 0.285
        self.stds = tensor(RES)
        self.delta = tensor(RES)
        self.soft_lo, self.soft_hi = tensor(m.jnt_range[1:].T)
        self.progress = 1.0
        for key in ["ages", "quiet", "rise_age", "streak", "stage"]:
            setattr(self, key, torch.zeros(n, dtype=torch.long))
        self.start_new = torch.full((n,), -2)
        self.ever = torch.zeros(n, dtype=torch.bool)
        self.touch = self.ever.clone()
        self.stat = torch.zeros(n, 27)
        self.reset_done(torch.arange(n))

    def reset_done(self, ids):
        for i in ids.tolist():
            ang = self.rng.choice([0.0, 0.0, 1.3, -1.3, 3.1])
            r = self.robots[i]
            r.reset(ang)
            for _ in range(25):
                r.step(np.zeros(12), False, np.zeros(3))
            if ang == 0:
                r.d.qvel[1] += self.rng.uniform(-1.5, 1.5)
            self.stage[i] = sr_reward.FAST if ang == 0 else sr_reward.RISE
        for x in (
            self.ages,
            self.quiet,
            self.rise_age,
            self.streak,
            self.ever,
            self.touch,
            self.stat,
        ):
            x[ids] = 0

    def privileged(self):
        return tensor(
            [
                np.r_[
                    r.h.flatten(),
                    r.d.qvel[:3],
                    r.d.qpos[2],
                    r.loads / 100,
                    r.tau / LIMIT,
                    np.zeros(3),
                    1.0,
                    float(r.meas[8] > 5),
                    0.0,
                ]
                for r in self.robots
            ]
        )

    def advice(self, teacher):
        obs = torch.stack([r.inputs(np.zeros(3))[0] for r in self.robots])
        q = tensor([r.d.qpos[7:] for r in self.robots])
        target = (self.q0 + teacher(obs) * tensor(SCALE) - q) / self.delta
        return (
            target.clamp(-2.0, 2.0),
            tensor([float(r.stable()) for r in self.robots]),
            None,
        )

    def step(self, actions):
        rs = self.robots
        self.last = tensor([r.target for r in rs])
        for r, a in zip(rs, actions.numpy(), strict=True):
            r.step(a, True, np.zeros(3))
        self.ages += 1
        p = self.env
        p.target = tensor([r.target for r in rs])
        p.q = tensor([r.d.qpos for r in rs])
        p.v = tensor([r.d.qvel for r in rs])
        p.meas = tensor([r.meas for r in rs])
        up = tensor([-r.gravity[2] for r in rs])
        stable = torch.tensor([r.stable() for r in rs])
        self.streak = (self.streak + 1) * stable
        contact = p.meas[:, 8] > 5
        counts = tensor([(r.loads > 2).sum() for r in rs])
        rew = sr_reward.reward(
            self,
            actions,
            up,
            p.q[:, 2],
            counts,
            p.meas[:, 8],
            stable,
            torch.zeros_like(stable),
            contact,
        )
        self.touch |= contact
        self.ever |= self.streak >= 25
        done = self.ages >= self.cfg["episode_steps"]
        return rew, done, torch.zeros_like(done), torch.where(done)[0]
