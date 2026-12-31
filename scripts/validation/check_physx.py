"""Verify tracking-body frames for arbitrary reference poses after the MJCF to USD transfer."""

import json
from pathlib import Path

import numpy as np
import torch
from actor import rotmat
from common import D, arr, dump_json, ends, starts
from isaac_eval import Physx
from scipy.spatial.transform import Rotation

if __name__ == "__main__":
    n = 40
    model = json.loads(Path("assets/g1/meta.json").read_text())
    rng = np.random.default_rng(617)
    f = rng.integers(starts, ends)
    p, R, v, w, q, qd = [arr(k)[f] for k in ("root_p", "root_R", "root_v", "root_w", "q", "qd")]
    quat = Rotation.from_matrix(R).as_quat(scalar_first=True)
    local_omega = np.einsum("nji,nj->ni", R, w)
    x = torch.tensor(np.column_stack([p, quat, q, v, local_omega, qd]), dtype=torch.float32)
    sim = Physx("cpu", n)
    try:
        state = sim.reset(x)
        pose = sim.read("link_pose")
        order = [sim.view.body_names.index(k) for k in model["tracked_bodies"]]
        tr = pose[:, order]
        positions = tr[:, :, :3] - sim.off[:, None, :]
        rotations = rotmat(tr[:, :, [6, 3, 4, 5]].reshape(-1, 4)).reshape(n, -1, 3, 3)
        err_pos = np.linalg.norm(positions.numpy() - arr("body_p")[f], axis=-1)
        err_matrix = np.abs(rotations.numpy() - arr("body_R")[f])
        err_state = np.abs(state.numpy() - x.numpy())
        # q and -q represent the same rotation.
        err_state[:, 3:7] = np.minimum(err_state[:, 3:7], np.abs(state[:, 3:7].numpy() + x[:, 3:7].numpy()))
        out = dict(
            seed=617,
            poses=n,
            tracked_links=len(order),
            max_position_m=float(err_pos.max()),
            max_rotation_entry=float(err_matrix.max()),
            max_state_error=float(err_state.max()),
            **sim.info,
        )
        print(out)
        assert err_pos.max() < 1.0e-4 and err_matrix.max() < 1.0e-4 and err_state.max() < 1.0e-4
        dump_json(D / "physx_fk.json", out)
    finally:
        sim.close()
