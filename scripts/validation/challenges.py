"""Paired high-motion windows, aligned by reference time. Separate from full-clip metrics."""

import numpy as np
from common import D, checkpoint, names
from native import make_actor, rollout
from xmimic.model import load_model

shots = [
    ("sprint1_subject4", 199.0),
    ("jumps1_subject1", 221.8),
    ("dance1_subject1", 103.8),
    ("fightAndSports1_subject4", 27.0),
    ("dance1_subject2", 68.6),
    ("fight1_subject2", 220.6),
]
plans = {
    "base": {},
    "low_mu": {"mu": 0.3},
    "delay40": {"delay": 2},
    "side": {"force": [90.0, 112.0, 0.0], "onset": 100, "duration": 5},
    "landing": {"force": [0.0, 120.0, 0.0], "onset": 127, "duration": 5},
    "hard": {"force": [0.0, 200.0, 0.0], "onset": 127, "duration": 5},
}

if __name__ == "__main__":
    ck, digest, cfg = checkpoint(600)
    actor, width = make_actor(ck, cfg, *load_model())
    ids = np.array([names.index(s) for s, _ in shots])
    f0 = np.array([round(t * 50) for _, t in shots])
    for name, spec in plans.items():
        path = D / "challenges" / name
        if not (path / "run.json").exists():
            rollout(
                path,
                spec,
                actor,
                width,
                ids,
                f0,
                350,
                3,
                dict(backend="MuJoCo CPU", iteration=600, sha256=digest, clips=shots),
            )
