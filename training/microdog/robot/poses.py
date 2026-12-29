"""Leg poses for MicroDog, solved by inverse kinematics on the real model.

* stand: torso level at a given height, every foot right under its hip, soles
  flat on the floor (4-DOF legs; 3-DOF legs just put the ball under the hip).
* crouch: same, lower (the start of a hop / the pick-up posture).
"""

from __future__ import annotations

import math
from functools import lru_cache

import mujoco
import numpy as np
from scipy.optimize import least_squares

from microdog.robot.build import HIP_X, HIP_Z, LEG_ORDER


def _leg_qadr(m: mujoco.MjModel, leg: str, joints: tuple[str, ...]) -> list[int]:
    return [m.jnt_qposadr[m.joint(f"{leg}_{j}").id] for j in joints]


def solve_pose(m: mujoco.MjModel, height: float, foot_dx: float = 0.0, knee_sign: float = 1.0,
               ankle: bool = True, head: dict[str, float] | None = None, pitch: float = 0.0,
               foot_dx_rear: float | None = None) -> np.ndarray:
    """qpos with the torso centre at `height`, pitched `pitch` rad nose-down, soles flat
    on the floor, each foot `foot_dx` ahead of its hip (horizontally; rear feet
    `foot_dx_rear` if given)."""
    d = mujoco.MjData(m)
    q = np.zeros(m.nq)
    q[:7] = [0, 0, height, 1, 0, 0, 0]
    for name, v in (head or {}).items():
        q[m.jnt_qposadr[m.joint(name).id]] = v
    joints = ("hip_pitch", "knee", "ankle") if ankle else ("hip_pitch", "knee")
    # zero-pose foot orientation = sole flat (that is how the duck stands at q=0)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    r0 = {leg: d.xmat[m.site_bodyid[m.site(f"{leg}_foot").id]].reshape(3, 3).copy() for leg in LEG_ORDER}
    q[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]  # +pitch about y = nose down
    for leg in LEG_ORDER:
        adr = _leg_qadr(m, leg, joints)
        hip_x = (HIP_X if leg[0] == "F" else -HIP_X) * np.cos(pitch) + HIP_Z * np.sin(pitch)
        foot_body = m.site_bodyid[m.site(f"{leg}_foot").id]

        def resid(x):
            q[adr] = x
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            p = d.site(f"{leg}_foot").xpos
            dx = foot_dx if (leg[0] == "F" or foot_dx_rear is None) else foot_dx_rear
            r = [10 * (p[0] - hip_x - dx), 10 * foot_bottom_z(m, d, leg)]
            if ankle:  # sole flat: same foot orientation as in the zero pose
                rel = d.xmat[foot_body].reshape(3, 3) @ r0[leg].T
                r += [rel[0, 2], rel[2, 0]]
            return np.array(r)

        # initial guess: bend the knee in the chosen direction (left/right joints mirror)
        side = 1.0 if leg in ("FL", "RL") else -1.0
        x0 = np.array([-0.5, 1.0, 0.5][: len(adr)]) * knee_sign * side
        lo = [m.jnt_range[m.joint(f"{leg}_{j}").id][0] for j in joints]
        hi = [m.jnt_range[m.joint(f"{leg}_{j}").id][1] for j in joints]
        sol = least_squares(resid, x0, bounds=(lo, hi))
        q[adr] = sol.x
    return q


def foot_bottom_z(m: mujoco.MjModel, d: mujoco.MjData, leg: str) -> float:
    """Lowest point of the foot's collision geom (sole mesh or ball), world z. A skate leg: its lowest tire."""
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_collision") < 0:
        return min(_mesh_low(m, d, m.geom(f"{leg}_tire_{e}").id) for e in ("front", "rear"))
    g = m.geom(f"{leg}_foot_collision").id
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(d.geom_xpos[g][2] - m.geom_size[g][0])
    mid = m.geom_dataid[g]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    pts = m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return float(pts[:, 2].min())


def _mesh_low(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> float:
    mid = m.geom_dataid[g]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    return float((m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())


def pose_error(m: mujoco.MjModel, q: np.ndarray, ankle: bool = True) -> float:
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    err = 0.0
    pitch = 2 * np.arctan2(q[5], q[3])
    for leg in LEG_ORDER:
        hip_x = (HIP_X if leg[0] == "F" else -HIP_X) * np.cos(pitch) + HIP_Z * np.sin(pitch)
        p = d.site(f"{leg}_foot").xpos
        err = max(err, abs(p[0] - hip_x), abs(foot_bottom_z(m, d, leg)))
    return err


@lru_cache(maxsize=1)
def _model():
    """The compiled robot, its standing pose, where its feet stand, and the joint names."""
    from microdog.robot.build import build_spec, keyframe_poses

    m = build_spec(True).compile()
    stand = keyframe_poses(m, True)["STAND"]
    d = mujoco.MjData(m)
    d.qpos[:] = stand
    mujoco.mj_kinematics(m, d)
    foot = {leg: d.site(f"{leg}_foot").xpos.copy() for leg in LEG_ORDER}
    for leg in LEG_ORDER:  # standing sole orientation (world) = flat on the floor
        foot[leg + "_q"] = d.xquat[m.site_bodyid[m.site(f"{leg}_foot").id]].copy()
    names = [m.joint(j).name for j in range(1, m.njnt)]
    return m, stand, foot, names


def _rot(roll, pitch, yaw):
    """Body rotation: yaw (z), then pitch (+ = nose down, about y), then roll (+ = right side down, about x)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx
