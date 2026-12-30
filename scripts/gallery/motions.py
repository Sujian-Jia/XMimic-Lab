"""Procedural G1 targets. Run from the repository root after the upstream setup."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj

OUT = Path('tmp/gallery')
NAMES = ('step', 'punch', 'sway', 'press', 'stride', 'bow')


def pose(name, t, model, d):
    phase = 2*np.pi*t/3
    x, y = np.sin(phase), np.cos(phase)
    u = (1-y)/2
    d.qpos[:] = model.key_qpos[0]
    q = d.qpos[7:]
    knee = 0.28
    q[12:15] = 0
    for j, sign in [(15, 1), (22, -1)]:
        q[j:j+4] = [.12, sign*.19, 0, 1.12]
        if name == 'punch':
            hit = max(0, sign*np.sin(2*phase))**2
            q[j:j+4] = [-.53-.93*hit, sign*.24, -sign*.16, -.66+2*hit]
            q[12] = -.43*np.sin(2*phase)
            knee = .57+.12*np.cos(4*phase)
        elif name == 'sway':
            q[13] = .37*x
            q[j:j+4] = [-.18, sign*(1.24+.64*sign*x), 0, 1.28]
            knee = .38+.24*x*x
        elif name == 'press':
            q[j:j+4] = [-.52-1.96*u, sign*(.24+.3*u), 0, -.38+1.36*u]
            knee = .28+.76*(1-u)
        elif name == 'bow':
            q[14] = .48*u
            q[j:j+4] = [.13+.58*u, sign*.27, 0, 1.36]
            knee = .31+.45*u
        elif name in ('step', 'stride'):
            q[j:j+4] = [.09+sign*.63*np.sin(2*phase), sign*.21, 0, .53]
    shift = 0
    for j, sign in [(0, 1), (6, -1)]:
        k = knee
        offset = 0
        if name in ('step', 'stride'):
            swing = sign*np.sin(2*phase)
            lift = max(0, swing)**2
            k = .31+lift*(.92 if name == 'step' else .46)
            offset = -.35*lift if name == 'step' else .31*sign*np.cos(2*phase)
            shift = -.063*np.sin(2*phase)
        if name == 'bow':
            offset = -.065*u
        q[j:j+6] = [-.54*k+offset, 0, 0, k, -.46*k-offset, 0]
    mj.mj_forward(model, d)
    feet = [d.body('robot/'+side+'_ankle_roll_link').xpos.copy() for side in ('left','right')]
    d.qpos[2] += .035-min(p[2] for p in feet)
    d.qpos[0] += .50*t if name == 'stride' else -min(feet, key=lambda p:p[2])[0]
    d.qpos[1] = shift
    return np.r_[d.qpos[:3], 0, 0, 0, 1, q]


if __name__ == '__main__':
    model = mj.MjModel.from_xml_path('xmimic/assets/g1/scene.xml')
    d = mj.MjData(model)
    (OUT/'refs').mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or NAMES:
        assert name in NAMES
        rows = [pose(name, i/30, model, d) for i in range(201)]
        np.savetxt(OUT/'refs'/f'{name}.csv', rows, delimiter=',')
