"""Run the G1 scene with mjlab's Simulation lifecycle and a separate torch policy."""

import importlib.metadata as packages

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from xmimic.model import load_model


def scene(device, nworld):
    m, b = load_model()
    m.geom_friction[b["robot_geom_ids"], 0] = 1.0
    s = b["sim"]
    cfg = MujocoCfg(
        timestep=s["timestep"],
        integrator="implicitfast",
        impratio=s["impratio"],
        cone="pyramidal",
        solver="newton",
        iterations=s["iterations"],
        tolerance=s["tolerance"],
        ls_iterations=s["ls_iterations"],
        ls_tolerance=s["ls_tolerance"],
        ccd_iterations=s["ccd_iterations"],
    )
    sim = Simulation(
        nworld, SimulationCfg(nconmax=s["nconmax"], njmax=s["njmax"], mujoco=cfg), model=m, device=device
    )
    for k, v in s.items():
        if k not in ("nconmax", "njmax"):
            assert np.isclose(getattr(sim.mj_model.opt, k), v), k
    return sim, m, b


from transfer import options, run, worlds


class Mjlab:
    def __init__(self, device, n):
        self.sim, m, b = scene(device, n)
        assert b["qpos_adr"] == list(range(7, 36)) and b["actuator_of_joint"] == list(range(29))
        self.info = dict(
            backend="mjlab",
            mjlab=packages.version("mjlab"),
            mujoco=mujoco.__version__,
            mujoco_warp=packages.version("mujoco-warp"),
            warp=wp.__version__,
        )
        print(self.info, flush=True)

    def state(self):
        return torch.cat([self.sim.data.qpos[:], self.sim.data.qvel[:]], 1)

    def reset(self, x):
        self.sim.reset()
        d = self.sim.data
        d.qpos[:] = x[:, :36]
        d.qvel[:] = x[:, 36:]
        d.ctrl[:] = x[:, 7:36]
        d.qacc_warmstart[:] = 0.0
        return self.state()

    def step(self, u, active):
        self.sim.data.ctrl[:] = u
        for _ in range(4):
            self.sim.step()
        return self.state()


if __name__ == "__main__":
    args = options()
    ids = worlds(args)
    if args.device == "cpu":
        run(args, Mjlab(args.device, len(ids)), ids)
    else:
        wp.init()
        stream = torch.cuda.Stream(device=args.device)
        with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
            run(args, Mjlab(args.device, len(ids)), ids)
