"""A single double-precision MuJoCo implementation for JAX and PyTorch."""

import ctypes as ct
import sys

import mujoco as mj
import numpy as np
from common import D
from xmimic.model import load_model

DECIMATION = 4


class Physics:
    def __init__(self, states, threads, mu=1.0, mass=1.0):
        m, meta = load_model()
        assert (m.nq, m.nv, m.nu) == (36, 35, 29) and np.isclose(m.opt.timestep * DECIMATION, 0.02)
        assert meta["qpos_adr"] == list(range(7, 36)) and meta["dof_adr"] == list(range(6, 35))
        assert meta["actuator_of_joint"] == list(range(29))
        assert len(meta["ground_geom_ids"]) == 1 and meta["ground_geom_ids"][0] == m.geom("terrain").id
        m.geom_friction[meta["robot_geom_ids"], 0] = mu
        m.geom_friction[meta["ground_geom_ids"], 0] = mu
        torso = m.body("robot/torso_link").id
        if mass != 1.0:
            m.body_mass[torso] *= mass
            m.body_inertia[torso] *= mass
            mj.mj_setConst(m, mj.MjData(m))
        self.m = m
        self.worlds = [mj.MjData(m) for _ in states]
        self.state = np.array(states, dtype="f8", order="C", copy=True)
        self.slip = np.zeros((len(states), 2), "f8")
        for x, d in zip(states, self.worlds, strict=True):
            d.qpos[:] = x[:36]
            d.qvel[:] = x[36:]
            d.ctrl[:] = x[7:36]
        self.native = ct.CDLL(str(D / f"batch-{mj.__version__}-{sys.implementation.cache_tag}.so")).advance
        ptr = ct.c_void_p
        self.native.restype = ct.c_int
        self.native.argtypes = [ptr, ptr] + [ct.c_int] * 7 + [ptr] * 5
        self.ptrs = (ptr * len(states))(*(d._address for d in self.worlds))
        self.args = (
            m._address,
            self.ptrs,
            len(states),
            threads,
            DECIMATION,
            torso,
            *(m.body("robot/" + s + "_ankle_roll_link").id for s in ("left", "right")),
            m.geom("terrain").id,
        )

    def step(self, active, ctrl, force, substeps=DECIMATION):
        n = len(self.state)
        assert active.shape == (n,) and ctrl.shape == (n, 29) and force.shape == (n, 3)
        assert active.dtype == bool and ctrl.dtype == force.dtype == np.float32
        assert all(a.flags.c_contiguous for a in [active, ctrl, force])
        assert 1 <= substeps <= DECIMATION
        args = (*self.args[:4], substeps, *self.args[5:])
        err = self.native(*args, *(a.ctypes.data for a in [active, ctrl, force, self.state, self.slip]))
        if err:
            raise RuntimeError(f"MuJoCo warnings {err}")
        return self.state.astype("f4")
