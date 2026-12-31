"""Change the actor or MuJoCo version one at a time with the same native stepper."""

import mujoco
import numpy as np
import torch
from engine import Physics
from transfer import options, run, worlds


class Native:
    def __init__(self):
        self.info = dict(backend="Torch + native MuJoCo", mujoco=mujoco.__version__, threads=5)

    def reset(self, x):
        self.engine = Physics(x.numpy(), self.info["threads"])
        self.force = np.zeros((len(x), 3), dtype="f4")
        return x.clone()

    def step(self, u, active):
        states = self.engine.step(active, u.contiguous().numpy(), self.force)
        return torch.from_numpy(states)


if __name__ == "__main__":
    args = options()
    assert args.device == "cpu"
    run(args, Native(), worlds(args))
