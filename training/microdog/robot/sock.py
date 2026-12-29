"""A floppy, sock-shaped sock (pick v18). Physics: a chain of bunched-cloth capsules, leg tube (4) + foot (3) turned at
the heel, hinges that really bend +-69 deg. Looks: flattened overlapping ellipsoids (no collision), white cuff/heel/toe.
BUG FIXED: up to pick_v17 the hinge range 1.2 was read as DEGREES (MjSpec default), so the 'sock' was a rigid rod."""
import math

import mujoco

SEGS, LEG_SEGS, R, HALF, MASS = 7, 4, 0.008, 0.008, 0.025
SEG = 2 * (HALF + R) * 0.8
HEEL = math.radians(-95.0)  # the foot points away from the robot when the leg tube lies across the beak
WHITE, BLUE, STRIPE = [0.95, 0.95, 0.92, 1], [0.20, 0.42, 0.85, 1], [0.95, 0.45, 0.15, 1]


def sock_spec() -> mujoco.MjSpec:
    s = mujoco.MjSpec()
    s.compiler.degree = False
    parent = None
    for i in range(SEGS):
        if i == 0:
            b = s.worldbody.add_body(name="bone")
            b.add_freejoint(name="bone_joint")
        else:
            turn = HEEL if i == LEG_SEGS else 0.0
            # joint sits half a segment behind this body; at the heel the body frame is turned about that joint
            pos = [SEG / 2 + SEG / 2 * math.cos(turn), SEG / 2 * math.sin(turn), 0]
            b = parent.add_body(name=f"sock{i}", pos=pos, quat=[math.cos(turn / 2), 0, 0, math.sin(turn / 2)])
            for ax, nm in (([0, 1, 0], "p"), ([0, 0, 1], "y")):
                b.add_joint(name=f"sock{i}_{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax, pos=[-SEG / 2, 0, 0],
                            range=[-1.2, 1.2], limited=True, stiffness=0.0002, damping=0.0001, armature=1e-5)
        b.add_geom(name=f"seg{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[R, HALF, 0],
                   quat=[0.7071068, 0, 0.7071068, 0], mass=MASS / SEGS, rgba=[0, 0, 0, 0], contype=0, conaffinity=1,
                   friction=[1.2, 0.02, 0.002], condim=4, solref=[0.01, 1], solimp=[0.8, 0.95, 0.002, 0.5, 2])
        col = WHITE if i in (0, LEG_SEGS, SEGS - 1) else (STRIPE if i == 1 else BLUE)
        w = {0: 0.0145, LEG_SEGS: 0.0165, SEGS - 1: 0.0125}.get(i, 0.0145)
        b.add_geom(name=f"look{i}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.0185, w, R * 1.05], mass=0.0,
                   contype=0, conaffinity=0, group=2, rgba=col)
        parent = b
    return s
