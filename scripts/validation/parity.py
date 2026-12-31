import sys

import numpy as np
import torch
from actor import Actor, References
from common import D, checkpoint, dump_json, ends

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
report = {}


def compare(key, y, truth):
    err = np.abs(y.detach().cpu().numpy() - truth)
    print(key, err.max(), err.mean(), flush=True)
    report[key] = {"max_abs": float(err.max()), "mean_abs": float(err.mean())}


with torch.no_grad(), np.load(D / "oracle.npz") as v:

    def get(key):
        return torch.tensor(v[key], device=device)

    ref = References(device)
    policy = Actor(600, device)
    obs = policy.obs(get("x"), get("prev"), ref.R[get("f")])
    goal = ref.goal(get("f"), torch.tensor(ends[v["ids"]], device=device))
    compare("obs", obs, v["obs"])
    compare("goals", goal, v["goal"])
    compare("body", policy.body(obs, goal), v["body"])
    compare("same_input_actor", policy.apply(get("hist"), get("goal")), v["a"])
    h = get("hist")
    h[:, -1] = obs
    y = policy.apply(h, goal)
    compare("full_actor", y, v["a"])
    compare("recorded_actor", y, v["recorded"])
    for it in (250, 500, 600):
        with np.load(checkpoint(it)[0]) as z:
            p = Actor(it, device)
            compare(
                "train_test_" + str(it),
                p.apply(torch.tensor(z["test_oh"], device=device), torch.tensor(z["test_g"], device=device)),
                z["test_a"],
            )
    dump_json(D / ("parity-" + device.replace(":", "") + ".json"), report)
    assert (
        report["obs"]["max_abs"] < 2.0e-5
        and report["goals"]["max_abs"] < 1.0e-4
        and report["body"]["max_abs"] < 2.0e-4
    )
    assert report["full_actor"]["mean_abs"] < 0.002 and report["full_actor"]["max_abs"] < 0.02
