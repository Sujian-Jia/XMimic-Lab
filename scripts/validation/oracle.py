"""Save paired, same-input test vectors for the PyTorch port. Local only."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from common import D, arr, checkpoint, names, starts
from xmimic.evaluate import load_ckpt
from xmimic.kin import Kinematics
from xmimic.mdp import MDP
from xmimic.model import load_model
from xmimic.rot import mv3, quat_to_mat
from xmimic.sim import XiLayout

from xmimic import nets

m, meta = load_model()
feet = [meta["tracked_bodies"].index(s + "_ankle_roll_link") for s in ("left", "right")]
task = MDP(Kinematics(meta), meta["default_joint_pos"], feet, XiLayout(meta).dim)
g = arr("goals")
R = arr("root_R")
ck, _, cfg = checkpoint(600)
params, bufs, _ = load_ckpt(ck)
nets.configure(cfg)
ref = (
    15,
    jnp.array(meta["default_joint_pos"]),
    jnp.array(meta["action_scale"]),
    cfg["action_prior_rho"],
    jnp.asarray(-m.actuator_biasprm[:, 2] / m.actuator_gainprm[:, 0], dtype="f4"),
)


@jax.jit
def compute(x, h, prev, rR, goal):
    r = quat_to_mat(x[:, 3:7])
    S = (x[:, :3], r, x[:, 36:39], mv3(r, x[:, 39:42]), x[:, 7:36], x[:, 42:])
    o = task.obs(SimpleNamespace(root_R=rR), S, prev, jnp.zeros((len(x), task.xi_dim)), jnp.arange(len(x)))
    h = h.at[:, -1].set(o)
    body = nets.PBODY.now(o, nets.PBODY.goal(goal)[1])
    a = nets.pi_apply(params, bufs, h, goal, ref)
    return o, body, a


with np.load(D / "native/600/base/trace.npz") as z:
    offsets = np.r_[0, z["counts"].cumsum()[:-1]]
    rng = np.random.default_rng(3514)
    ids = np.tile(np.arange(len(names)), 10)
    t = rng.integers(1, z["counts"][ids] - 1)
    f = starts[ids] + t
    post, controls, initial = z["post"], z["a"], z["initial"]
    x = post[offsets[ids] + t - 1]
    prev = controls[offsets[ids] + t - 1]
    hist = np.zeros((len(f), 10, 99), "f4")
    for j in range(10):
        # The controller repeats its first observation until ten are available.
        step = np.maximum(0, t - 9 + j)
        ix = offsets[ids] + np.maximum(0, step - 1)
        xx = np.where(step[:, None] == 0, initial[ids], post[ix])
        pp = np.where(step[:, None] == 0, 0.0, controls[ix])
        hist[:, j] = compute(xx, hist, pp, R[starts[ids] + step], g[f])[0]
    obs, body, a = compute(x, hist, prev, R[f], g[f])
    recorded = controls[offsets[ids] + t]
    delta = np.abs(recorded - np.asarray(a))
    print("JAX sampled action vs original trace", delta.mean(), delta.max())
    assert delta.mean() < 0.002 and delta.max() < 0.05
    np.savez(
        D / "oracle.npz",
        ids=ids,
        f=f,
        x=x,
        hist=hist,
        prev=prev,
        goal=g[f],
        obs=obs,
        body=body,
        a=a,
        recorded=recorded,
    )
