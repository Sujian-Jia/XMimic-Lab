"""Torch inference for the frozen 29-DoF LAFAN1 actor. No JAX training runtime."""

import json
from pathlib import Path

import numpy as np
import torch
from common import arr, checkpoint
from torch.nn.functional import elu
from xmimic.body_layout import point_layout


def mv(rot, vec):
    return (rot * vec.unsqueeze(-2)).sum(-1)


def rotmat(q):
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(-1, 3, 3)


class References:
    def __init__(self, device):
        self.device = device
        self.p, self.R, self.v, self.w, self.q, self.qd = [
            torch.tensor(arr(k), device=device) for k in ("root_p", "root_R", "root_v", "root_w", "q", "qd")
        ]
        self.look = torch.arange(1, 11, device=device)
        self.local = torch.cat([mv(self.R.mT, self.v), mv(self.R.mT, self.w), self.q, 0.1 * self.qd], 1)

    def goal(self, f, end):
        fut = torch.minimum(f[:, None] + self.look, end[:, None])
        x, y = self.R[f, 0, 0], self.R[f, 1, 0]
        n = torch.sqrt(x * x + y * y + 1.0e-9)
        c, s = x / n, y / n
        zero = torch.zeros_like(c)
        h = torch.stack((c, s, zero, -s, c, zero, zero, zero, zero + 1), -1).reshape(-1, 1, 3, 3)
        dp = mv(h, self.p[fut] - self.p[f, None])
        rot = (h @ self.R[fut])[..., :, :2].flatten(-2)
        return torch.cat([dp, rot, self.local[fut]], -1).flatten(1)


class Actor:
    def __init__(self, iteration, device):
        self.device = device
        torch.backends.cuda.matmul.allow_tf32 = False

        def tensor(v, dtype=torch.float32):
            return torch.tensor(v, dtype=dtype, device=device)

        ck, self.sha, cfg = checkpoint(iteration)
        assert cfg["pi_act"] == "elu" and not cfg["pi_gate"] and not cfg["pi_res"]
        self.iteration = iteration
        self.rho = cfg["action_prior_rho"]
        with np.load(ck) as z:

            def net(name, n):
                return [
                    (tensor(z[f"{name}.{i}.w"], torch.bfloat16).float(), tensor(z[f"{name}.{i}.b"]))
                    for i in range(n)
                ]

            self.enc, self.dec = net("enc", 4), net("dec", 6)
            self.omu, self.osd = tensor(z["obs_norm.mean"]), torch.sqrt(tensor(z["obs_norm.var"]) + 1.0e-4)
            self.gmu, self.gsd = tensor(z["goal_norm.mean"]), torch.sqrt(tensor(z["goal_norm.var"]) + 1.0e-4)
        meta = json.loads(Path("assets/g1/meta.json").read_text())
        self.q0 = tensor(meta["default_joint_pos"])
        self.scale = tensor(meta["action_scale"])
        exact = meta["exact"]
        self.kp = tensor(exact["actuator_gainprm"])[:, 0]
        self.kd = -tensor(exact["actuator_biasprm"])[:, 2]
        self.ratio = tensor(
            -np.array(exact["actuator_biasprm"])[:, 2] / np.array(exact["actuator_gainprm"])[:, 0]
        )
        self.parents = meta["kin_parent"]
        assert meta["kin_joint_idx"] == list(range(-1, 29))
        self.op = tensor(meta["kin_off_p"])
        self.oR = tensor(meta["kin_off_R"])
        self.axes = tensor(meta["kin_axes"])
        self.eye = torch.eye(3, device=device)
        ax, ay, az = self.axes[1:].unbind(1)
        zero = ax * 0
        self.skew = torch.stack((zero, -az, ay, az, zero, -ax, -ay, ax, zero), -1).reshape(29, 3, 3)
        self.outer = self.axes[1:, :, None] * self.axes[1:, None, :]
        bodies, off, radii = zip(*point_layout(meta["kin_body_names"]), strict=True)
        self.bodies = tensor(bodies, torch.long)
        self.off = tensor(off)
        self.r = tensor(radii)
        self.idx = tensor([0, 1, 2, 4, 6, 9], torch.long)
        # Use breadth levels of the exported tree so branches advance in parallel.
        self.levels = []
        prev = [0]
        order = [0]
        while True:
            level = [i for i, p in enumerate(self.parents) if p in prev]
            if not level:
                break
            parent = tensor([prev.index(self.parents[i]) for i in level], torch.long)
            nodes = tensor(level, torch.long)
            self.levels.append((parent, nodes - 1, self.op[nodes], self.oR[nodes], self.axes[nodes]))
            order.extend(level)
            prev = level
        assert sorted(order) == list(range(30))
        self.bodies = tensor([order.index(i) for i in bodies], torch.long)

    def points(self, q, qd, w):
        n = q.shape[0]
        sn, cs = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
        rotations = cs * self.eye + (1 - cs) * self.outer + sn * self.skew
        p = torch.zeros((n, 1, 3), device=q.device)
        r = self.eye.expand(n, 1, 3, 3)
        v = p
        om = w[:, None]
        states = [(p, r, v, om)]
        for parent, joints, offset, fixed, axis in self.levels:
            rp = r[:, parent]
            off = mv(rp, offset)
            p = p[:, parent] + off
            op = om[:, parent]
            v = v[:, parent] + torch.linalg.cross(op, off)
            before = rp @ fixed
            om = op + mv(before, axis) * qd[:, joints, None]
            r = before @ rotations[:, joints]
            states.append((p, r, v, om))
        p, r, v, om = [torch.cat(field, 1)[:, self.bodies] for field in zip(*states, strict=True)]
        d = mv(r, self.off)
        return p + d, v + torch.linalg.cross(om, d)

    def body(self, o, g):
        n = g.shape[0]
        frames = g.view(n, 10, 73)[:, self.idx]
        u = frames.reshape(-1, 73)
        up = torch.stack((u[:, 7], u[:, 8], u[:, 3] * u[:, 6] - u[:, 5] * u[:, 4]), 1)
        # One FK batch for six goal frames plus the measured pose.
        q = torch.cat([u[:, 15:44], o[:, :29] + self.q0])
        qd = torch.cat([10 * u[:, 44:], o[:, 29:58]])
        w = torch.cat([u[:, 12:15], o[:, 58:61]])
        x, v = self.points(q, qd, w)
        gx, gv = x[:-n], v[:-n]
        h = (u[:, 2:3] + (gx * up[:, None]).sum(-1) - self.r).reshape(n, 6, 23)
        h = h - h.amin(dim=(1, 2), keepdim=True)
        gx = gx.reshape(n, 6, 69)[:, 0] / 0.3
        gv = gv.reshape(n, 6, 69)[:, 0]
        first = torch.cat([gx, gv, h[:, 0] / 0.3, torch.exp(-h[:, 0] / 0.03)], 1)
        x, v = x[-n:], v[-n:]
        height = (x * (-o[:, None, 61:64])).sum(-1) - self.r
        height = height - height.amin(dim=1, keepdim=True)
        err = torch.cat([(x.flatten(1) - 0.3 * gx) / 0.1, v.flatten(1) - gv], 1)
        return torch.cat([err.clamp(-5, 5), height / 0.3, torch.exp(-height / 0.03), first], 1)

    def obs(self, x, prev, rR):
        R = rotmat(x[:, 3:7])
        w = mv(R.mT, mv(R, x[:, 39:42]))
        return torch.cat(
            [x[:, 7:36] - self.q0, x[:, 42:], w, -R[:, 2], prev, (R.mT @ rR)[:, :, :2].flatten(1)], 1
        )

    def apply(self, h, g):
        def mlp(x, net):
            for i, (weight, bias) in enumerate(net):
                x = x.bfloat16().float() @ weight + bias
                if i < len(net) - 1:
                    x = elu(x)
            return x

        gn = (g - self.gmu) / self.gsd
        z = torch.tanh(mlp(gn, self.enc))
        obs = ((h - self.omu) / self.osd).flatten(1)
        features = torch.cat((z, gn[:, :219], obs, self.body(h[:, -1], g)), 1)
        delta = mlp(features, self.dec)
        prior = (g[:, 15:44] - self.q0 + self.rho * self.ratio * (10 * g[:, 44:73])) / self.scale
        return delta + prior

    def step(self, x, h, prev, f, end, ref, fresh):
        obs = self.obs(x, prev, ref.R[f])
        h = torch.where(fresh, obs[:, None], torch.cat([h[:, 1:], obs[:, None]], 1))
        a = self.apply(h, ref.goal(f, end))
        return h, a, self.q0 + self.scale * a
