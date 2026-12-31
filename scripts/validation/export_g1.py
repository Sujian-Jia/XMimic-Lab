"""Reduce fixed links by the parallel-axis theorem and export collision geometry for PhysX."""

import mujoco as mj
import numpy as np
from common import D, dump_json
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from xmimic.model import load_model

m, b = load_model()
data = mj.MjData(m)
mj.mj_forward(m, data)
assert not np.any(m.qpos0[7:]) and not np.any(m.jnt_pos)
assert not (m.dof_damping.any() or m.jnt_stiffness.any() or m.dof_frictionloss.any())


def quat(R):
    return Rotation.from_matrix(R).as_quat(scalar_first=True)


def inertia(i):
    members = np.where((m.body_weldid == i) & (m.body_mass > 0))[0]
    mass = m.body_mass[members].sum()
    rot = data.xmat[i].reshape(3, 3)
    centers = (data.xipos[members] - data.xpos[i]) @ rot
    com = np.average(centers, axis=0, weights=m.body_mass[members])
    tensor = np.zeros((3, 3))
    for j, delta in zip(members, centers - com, strict=True):
        Q = rot.T @ data.ximat[j].reshape(3, 3)
        tensor += Q @ np.diag(m.body_inertia[j]) @ Q.T + m.body_mass[j] * (
            delta @ delta * np.eye(3) - np.outer(delta, delta)
        )
    diag, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    assert diag.min() > 0 and np.allclose(axes @ np.diag(diag) @ axes.T, tensor)
    return dict(mass=float(mass), com=com.tolist(), diag=diag.tolist(), principal=quat(axes).tolist())


def collider(i, g):
    R = data.xmat[i].reshape(3, 3).T
    rotation = R @ data.geom_xmat[g].reshape(3, 3)
    pos = R @ (data.geom_xpos[g] - data.xpos[i])
    if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE:
        return dict(center=pos.tolist(), radius=float(m.geom_size[g, 0]))
    if m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
        r, h = m.geom_size[g, :2]
        a = np.arange(32) * 2 * np.pi / 32
        points = np.array([(r * np.cos(t), r * np.sin(t), z) for t in a for z in (-h, h)])
    else:
        assert m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH
        mesh = m.geom_dataid[g]
        k = m.mesh_vertadr[mesh]
        points = m.mesh_vert[k : k + m.mesh_vertnum[mesh]]
    points = points @ rotation.T + pos
    hull = ConvexHull(points)
    used = hull.vertices
    xyz = points[used]
    rev = np.zeros(len(points), dtype=int)
    rev[used] = np.arange(len(used))
    faces = rev[hull.simplices]
    a, bb, c = xyz[faces].transpose(1, 0, 2)
    inner = (np.cross(bb - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[inner] = faces[inner, ::-1]
    return dict(points=xyz.tolist(), indices=faces.reshape(-1).tolist())


links = []
for k, name in enumerate(b["kin_body_names"]):
    body = m.body("robot/" + name).id
    assert m.body_weldid[body] == body
    colliders = [
        collider(body, i)
        for i in range(m.ngeom)
        if m.body_weldid[m.geom_bodyid[i]] == body and m.geom_conaffinity[i]
    ]
    link = dict(
        name=name,
        pos=data.xpos[body].tolist(),
        quat=data.xquat[body].tolist(),
        colliders=colliders,
        **inertia(body),
    )
    if k:
        joint = m.body_jntadr[body]
        assert joint == k and b["joint_names"][k - 1] == m.joint(joint).name.split("/")[-1]
        axis = m.jnt_axis[joint]
        assert axis.max() == 1 and np.count_nonzero(axis) == 1
        link["joint"] = dict(
            name=b["joint_names"][k - 1],
            axis="XYZ"[int(axis.argmax())],
            parent=b["kin_body_names"][b["kin_parent"][k]],
            pos=m.body_pos[body].tolist(),
            quat=m.body_quat[body].tolist(),
            limits=m.jnt_range[joint].tolist(),
            armature=float(m.dof_armature[5 + k]),
            kp=float(m.actuator_gainprm[k - 1, 0]),
            kd=float(-m.actuator_biasprm[k - 1, 2]),
            effort=float(m.actuator_forcerange[k - 1, 1]),
        )
    links.append(link)
total = sum(row["mass"] for row in links)
assert abs(total - m.body_mass.sum()) < 1e-8 and len(links) == 30
dump_json(D / "g1.json", dict(links=links, mass=total, dt=m.opt.timestep))
print("reduced links", len(links), "mass", total, "colliders", sum(len(row["colliders"]) for row in links))
