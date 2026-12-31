"""Build a headless Isaac Lab / OvPhysX scene using locally generated G1 link inertias."""

import json
import math

import numpy as np
from common import D
from isaaclab_ov.physics.ovphysx_manager import (
    OvPhysxBackend,
    OvPhysxBackendCfg,
    OvPhysxManager,
)
from isaaclab_ov.sim.views.ovphysx_view import OvPhysxView
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from pxr import UsdPhysics as P


def schema(prim, token):
    current = prim.GetMetadata("apiSchemas") or Sdf.TokenListOp()
    items = list(current.GetAppliedItems())
    if token not in items:
        items.append(token)
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(items))


def attr(prim, key, kind, value):
    prim.CreateAttribute(key, getattr(Sdf.ValueTypeNames, kind), custom=False).Set(value)


def robot(stage, path, links, material):
    group = UsdGeom.Xform.Define(stage, path)
    group.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
    for body in links:
        node = path + "/" + body["name"]
        link = UsdGeom.Xform.Define(stage, node)
        link.AddTranslateOp().Set(Gf.Vec3d(*body["pos"]) + Gf.Vec3d(0, 0, 0.8))
        link.AddOrientOp().Set(Gf.Quatf(*body["quat"]))
        prim = link.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        mass = P.MassAPI.Apply(prim)
        mass.CreateMassAttr(body["mass"])
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*body["com"]))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*body["diag"]))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(*body["principal"]))
        schema(prim, "PhysxRigidBodyAPI")
        for key, val in [("linearDamping", 0.0), ("angularDamping", 0.0), ("maxDepenetrationVelocity", 10.0)]:
            attr(prim, "physxRigidBody:" + key, "Float", val)
        if "joint" not in body:
            P.ArticulationRootAPI.Apply(prim)
            schema(prim, "PhysxArticulationAPI")
            attr(prim, "physxArticulation:enabledSelfCollisions", "Bool", False)
            attr(prim, "physxArticulation:solverPositionIterationCount", "Int", 8)
            attr(prim, "physxArticulation:solverVelocityIterationCount", "Int", 2)
            attr(prim, "physxArticulation:sleepThreshold", "Float", 0.0)
        for i, col in enumerate(body["colliders"]):
            where = node + "/collision_" + str(i)
            if "radius" in col:
                geom = UsdGeom.Sphere.Define(stage, where)
                geom.CreateRadiusAttr(col["radius"])
                geom.AddTranslateOp().Set(Gf.Vec3d(*col["center"]))
            else:
                geom = UsdGeom.Mesh.Define(stage, where)
                geom.CreateSubdivisionSchemeAttr("none")
                geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(col["points"], dtype="f4")))
                geom.CreateFaceVertexIndicesAttr(col["indices"])
                geom.CreateFaceVertexCountsAttr([3] * (len(col["indices"]) // 3))
                P.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
            shape = geom.GetPrim()
            P.CollisionAPI.Apply(shape)
            schema(shape, "PhysxCollisionAPI")
            attr(shape, "physxCollision:contactOffset", "Float", 0.002)
            attr(shape, "physxCollision:restOffset", "Float", 0.0)
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(material, materialPurpose="physics")
        if "joint" not in body:
            continue
        j = body["joint"]
        hinge = P.RevoluteJoint.Define(stage, path + "/joints/" + j["name"])
        hinge.CreateBody0Rel().SetTargets([path + "/" + j["parent"]])
        hinge.CreateBody1Rel().SetTargets([node])
        hinge.CreateAxisAttr(j["axis"])
        hinge.CreateLocalPos0Attr(Gf.Vec3f(*j["pos"]))
        hinge.CreateLocalPos1Attr(Gf.Vec3f(0))
        hinge.CreateLocalRot0Attr(Gf.Quatf(*j["quat"]))
        hinge.CreateLocalRot1Attr(Gf.Quatf(1))
        hinge.CreateLowerLimitAttr(math.degrees(j["limits"][0]))
        hinge.CreateUpperLimitAttr(math.degrees(j["limits"][1]))
        joint = hinge.GetPrim()
        drive = P.DriveAPI.Apply(joint, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(math.radians(j["kp"]))
        drive.CreateDampingAttr(math.radians(j["kd"]))
        drive.CreateMaxForceAttr(j["effort"])
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
        schema(joint, "NewtonJointAPI")
        attr(joint, "newton:armature", "Float", j["armature"])


def make_stage(device, offsets, g1):
    OvPhysxManager._ensure_physx_schemas_registered()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    P.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(200)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene = P.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    prim = scene.GetPrim()
    schema(prim, "PhysxSceneAPI")
    gpu = device.startswith("cuda")
    attr(prim, "physxScene:enableGPUDynamics", "Bool", gpu)
    attr(prim, "physxScene:broadphaseType", "Token", "GPU" if gpu else "MBP")
    attr(prim, "physxScene:timeStepsPerSecond", "Int", 200)
    attr(prim, "physxScene:solverType", "Token", "TGS")
    mat = UsdShade.Material.Define(stage, "/World/Surface")
    surface = P.MaterialAPI.Apply(mat.GetPrim())
    surface.CreateStaticFrictionAttr(1.0)
    surface.CreateDynamicFrictionAttr(1.0)
    surface.CreateRestitutionAttr(0.0)
    floor = UsdGeom.Plane.Define(stage, "/World/Ground")
    floor.CreateAxisAttr("Z")
    floor.CreateWidthAttr(1000.0)
    floor.CreateLengthAttr(1000.0)
    P.CollisionAPI.Apply(floor.GetPrim())
    schema(floor.GetPrim(), "PhysxCollisionAPI")
    attr(floor.GetPrim(), "physxCollision:contactOffset", "Float", 0.002)
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat, materialPurpose="physics")
    robot(stage, "/World/G000", g1["links"], mat)
    for k, offset in enumerate(offsets[1:], start=1):
        instance = UsdGeom.Xform.Define(stage, f"/World/G{k:03d}")
        instance.GetPrim().GetReferences().AddInternalReference("/World/G000")
        instance.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*offset.tolist()))
    return stage.GetRootLayer().ExportToString()


SPACING = 64


def setup(device, n):
    g1 = json.loads((D / "g1.json").read_text())
    # Place the origin first. Recentre the rest to limit float32 precision loss.
    assert 1 <= n <= 49
    offsets = np.array(
        [[((i + 3) % 7 - 3) * SPACING, ((i // 7 + 3) % 7 - 3) * SPACING, 0] for i in range(n)], dtype="f4"
    )
    scene = make_stage(device, offsets, g1)
    runtime = OvPhysxBackend(OvPhysxBackendCfg(device=device))
    try:
        runtime.load(scene)
        if device.startswith("cuda"):
            # Initialize DirectGPU bindings before reset. No warmup state is scored.
            runtime.physx.warmup()
        runtime.physx.update_articulations_kinematic()
        view = OvPhysxView(runtime.physx, pattern="/World/G*/pelvis", device=device)
        view.binding_for("articulation_root_pose")
        print("Loaded", view.count, "G1s with", view.dof_count, "DoF each", flush=True)
        assert view.count == n and view.dof_count == 29
        return runtime, view, offsets, g1
    except BaseException:
        runtime.close()
        raise


if __name__ == "__main__":
    runtime, view, offsets, g1 = setup("cpu", 2)
    try:
        print(view.prim_paths, view.body_names, view.dof_names)
        for k in [
            "root_pose",
            "root_velocity",
            "dof_stiffness",
            "dof_damping",
            "dof_armature",
            "dof_max_force",
            "dof_position",
            "body_mass",
            "body_com_pose",
            "dof_limit",
        ]:
            a = view.get_attribute("articulation_" + k).numpy()
            print(k, a.shape, a.reshape(-1)[:6], flush=True)
        runtime.physx.step_sync(dt=0.005)
        print("first step", view.get_attribute("articulation_root_pose").numpy())
    finally:
        view.close()
        runtime.close()
