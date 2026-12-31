"""Isaac Lab 3.1 OvPhysX adapter. Articulation properties are read back before rollout."""

import importlib.metadata as packages

import numpy as np
import torch
import warp as wp
from actor import mv, rotmat
from common import D, dump_json
from physx_stage import SPACING, setup
from transfer import options, run, worlds


class Physx:
    def __init__(self, device, n):
        self.dev = device
        self.runtime, self.view, offsets, self.g1 = setup(device, n)
        self.n = n
        self.min_gap = torch.tensor(float(SPACING), device=device)
        self.dt = self.g1["dt"]
        self.inputs = {}
        self.buffers = {}
        self.gpu = device.startswith("cuda")
        self.links = self.g1["links"]
        self.off = torch.tensor(offsets, device=device)
        paths = [f"/World/G{i:03d}/pelvis" for i in range(n)]
        assert self.view.prim_paths == paths, self.view.prim_paths[:4]
        self.joints = [link["joint"] for link in self.links[1:]]
        joint_names = [j["name"] for j in self.joints]
        self.in_order = torch.tensor([joint_names.index(s) for s in self.view.dof_names], device=device)
        self.out_order = self.in_order.argsort()
        self.com = torch.tensor(self.links[0]["com"], device=device)
        self.xyz_max = torch.zeros(2, device=device)
        errors = {}

        def compare(key, expected, actual):
            error = float(np.max(np.abs(expected - actual)))
            errors[key] = error
            if not np.allclose(actual, expected, atol=1.0e-5, rtol=1.0e-5):
                raise ValueError((key, error, expected[:3], actual[0, :3]))

        order = self.out_order.cpu().numpy()
        for name, field in [
            ("stiffness", "kp"),
            ("damping", "kd"),
            ("armature", "armature"),
            ("max_force", "effort"),
            ("limit", "limits"),
        ]:
            actual = self.view.get_attribute("articulation_dof_" + name).numpy()[:, order]
            compare(field, np.array([j[field] for j in self.joints]), actual)
        body_idx = [self.view.body_names.index(link["name"]) for link in self.links]
        for name, field in [("body_mass", "mass"), ("body_com_pose", "com")]:
            actual = self.view.get_attribute("articulation_" + name).numpy()[:, body_idx]
            if field == "com":
                actual = actual[:, :, :3]
            compare(field, np.array([l[field] for l in self.links]), actual)
        inertia = (
            self.view.get_attribute("articulation_body_inertia").numpy()[:, body_idx].reshape(n, 30, 3, 3)
        )
        compare("inertia", np.array([link["diag"] for link in self.links]), np.linalg.eigvalsh(inertia))
        self.info = dict(
            backend="Isaac Lab OvPhysX",
            isaaclab=packages.version("isaaclab"),
            ovphysx=packages.version("ovphysx"),
            warp=wp.__version__,
            parameter_max_abs=errors,
            physics_dt=self.dt,
            link_count=30,
            total_mass=self.g1["mass"],
            spacing=SPACING,
        )
        print(self.info, flush=True)

    def read(self, k):
        key = "articulation_" + k
        if key not in self.buffers:
            self.buffers[key] = self.view.get_attribute(key)
        else:
            self.view.read_into(key, self.buffers[key])
        if self.gpu:
            # PhysX owns its internal CUDA stream; wait before Torch consumes the view.
            torch.cuda.synchronize(self.dev)
        return wp.to_torch(self.buffers[key])

    def write(self, k, value):
        self.inputs[k] = value.contiguous()
        if self.gpu:
            torch.cuda.synchronize(self.dev)
        self.view.set_attribute("articulation_" + k, wp.from_torch(self.inputs[k]))

    def state(self):
        pose = self.read("root_pose")
        vel = self.read("root_velocity")
        q = self.read("dof_position")[:, self.out_order]
        qd = self.read("dof_velocity")[:, self.out_order]
        quat = pose[:, [6, 3, 4, 5]]
        R = rotmat(quat)
        omega = vel[:, 3:6]
        v = vel[:, :3] - torch.linalg.cross(omega, mv(R, self.com))
        pos = pose[:, :3] - self.off
        if self.n > 1:
            self.min_gap = torch.minimum(self.min_gap, torch.pdist(pose[:, :2]).amin())
        self.xyz_max = torch.maximum(self.xyz_max, pos[:, :2].abs().amax(0))
        return torch.cat([pos, quat, q, v, mv(R.mT, omega), qd], dim=1)

    def reset(self, x):
        R = rotmat(x[:, 3:7])
        omega = mv(R, x[:, 39:42])
        v = x[:, 36:39] + torch.linalg.cross(omega, mv(R, self.com))
        q = x[:, 7:36][:, self.in_order]
        self.write("root_pose", torch.cat([x[:, :3] + self.off, x[:, [4, 5, 6, 3]]], 1))
        self.write("root_velocity", torch.cat([v, omega], 1))
        self.write("dof_position", q)
        self.write("dof_velocity", x[:, 42:][:, self.in_order])
        self.write("dof_position_target", q)
        self.runtime.physx.update_articulations_kinematic()
        return self.state()

    def step(self, u, active):
        self.write("dof_position_target", u[:, self.in_order])
        for _ in range(4):
            self.runtime.physx.step_sync(dt=self.dt)
        self.runtime.physx.update_articulations_kinematic()
        return self.state()

    def close(self):
        self.view.close()
        self.runtime.close()


def simulate(args):
    ids = worlds(args)
    for it in args.iterations:
        args.iterations = [it]
        dest = D / args.folder / str(it) / "base"
        if (dest / "run.json").exists():
            assert (dest / "separation.json").is_file()
            continue
        sim = Physx(args.device, len(ids))
        try:
            run(args, sim, ids)
            peak = sim.xyz_max.cpu().numpy()
            print("peak local displacement", peak)
            gap = float(sim.min_gap.item())
            print("Minimum XY gap", gap)
            assert gap > 5.0, "Check inter-world separation"
            dump_json(
                D / args.folder / str(it) / "base" / "separation.json",
                dict(spacing=SPACING, max_xy=peak.tolist(), min_gap=gap),
            )
        finally:
            sim.close()


if __name__ == "__main__":
    args = options()
    if args.device == "cpu":
        simulate(args)
    else:
        wp.init()
        stream = torch.cuda.Stream(device=args.device)
        with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
            simulate(args)
