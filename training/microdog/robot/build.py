"""Build the MicroDog MJCF: a real quadruped body made of Microduck parts.

    microduck_rl/.venv/bin/python -m microdog.robot.build [--no-ankle]

* BODY: a whole Micro Duck trunk in front and a headless one behind, both facing
  forward, joined by the printed spine (spine.py). Each half has its own battery.
* FOUR legs, each a complete Micro Duck leg from Pollen's CAD:
  hip_yaw -> hip_roll -> hip_pitch -> knee -> ankle, with the duck's sole.
  ``--no-ankle`` builds a variant with a rubber ball foot, for comparison.
* ONE head: the front duck's neck + head + beak (neck_pitch, head_pitch, head_yaw,
  head_roll, mouth). The beak (mouth servo) is the gripper.

Every joint keeps the duck's axis, range and sign convention. Legs are named
by position: FL, FR, RL, RR; front-left/rear-left use duck LEFT legs.
"""

from __future__ import annotations

import argparse
from pathlib import Path


import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DUCK_DIR = PROJECT_ROOT / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck"
DUCK_XML = DUCK_DIR / "robot_groundcontact.xml"
DUCK_XML_ROLLERS = DUCK_DIR / "robot_groundcontact_rollers.xml"  # same, with the roller skates on the feet
MESH_DIR = DUCK_DIR / "assets"

LEG_ORDER = ("FL", "FR", "RL", "RR")
LEG_SIDE = {"FL": "left", "FR": "right", "RL": "left", "RR": "right"}

_YAW = ("hip_yaw",)
LEG_JOINTS_4 = _YAW + ("hip_roll", "hip_pitch", "knee", "ankle")
LEG_JOINTS_3 = _YAW + ("hip_roll", "hip_pitch", "knee")
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth")

# ---- chassis geometry (m, kg). x forward, y left, z up; origin = chassis centre.
HIP_X = 0.062  # leg mount (duck yaw2roll origin) fore/aft
HIP_Y = 0.0175  # ... and sideways (the duck's own hip spacing)
HIP_Z = -0.020  # ... height, just under the floor plate
FOOT_BALL_R = 0.009  # --no-ankle variant: rubber ball foot
FOOT_BALL_MASS = 0.006

QUAT_DUCK_YAW2ROLL = [0, 1, 0, 0]  # as in the duck export
DUCK_YAW2ROLL = [0, 1, 0, 0]  # as in the duck export
# hip-yaw servo + bearing, in the yaw2roll frame (measured from the duck's trunk)
DUCK_YAW2ROLL = {"left": "yaw2roll", "right": "yaw2roll_2"}
DUCK_ANKLE = {"left": "ankle_left", "right": "ankle_right"}


def leg_joints(ankle: bool = True) -> tuple[str, ...]:
    return LEG_JOINTS_4 if ankle else LEG_JOINTS_3


def _duck(rollers: bool = False) -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(DUCK_XML_ROLLERS if rollers else DUCK_XML))
    s.meshdir = str(MESH_DIR)
    for k in list(s.keys):
        s.delete(k)
    for sen in list(s.sensors):
        s.delete(sen)
    return s


def _leg_spec(side: str, ankle: bool, skate: bool = False) -> mujoco.MjSpec:
    s = _duck(rollers=skate)
    keep = {f"{side}_{j}" for j in leg_joints(ankle)}
    for act in list(s.actuators):
        if act.target not in keep:
            s.delete(act)
    yaw2roll = s.body(DUCK_YAW2ROLL[side])
    yaw2roll.pos = [0, 0, 0]
    yaw2roll.quat = [1, 0, 0, 0]
    _name_collision_geoms(s)
    if skate:
        # name the wheels / tires HERE, before attaching: renaming geoms in the assembled dog's spec corrupts its
        # name lookup (spec.geom(name) returned other geoms, and mjlab's CollisionCfg uses it)
        L = side[0].upper()
        for j in list(s.joints):
            if j.name.startswith(f"passive_{L}") and j.name.endswith("_wheel"):
                pos = "front" if j.name[len("passive_") + 1] == "F" else "rear"
                j.name = f"passive_wheel_{pos}"
                for g in j.parent.geoms:
                    if g.classname.name == "collision" or g.contype or g.conaffinity:
                        g.name = f"tire_{pos}_mesh"
        _round_tires(s)
    if not ankle:
        ab = s.body(DUCK_ANKLE[side])
        shank, foot_pos = ab.parent, np.array(ab.pos)
        s.delete(ab)
        shank.add_geom(name=f"{side}_foot_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                       size=[FOOT_BALL_R, 0, 0], pos=foot_pos, mass=FOOT_BALL_MASS,
                       rgba=[0.15, 0.15, 0.15, 1], group=2)
        shank.add_site(name=f"{side}_foot", pos=foot_pos - np.array([0, 0, 0]))
    return s


# --- opening beak (after Pollen's ground-grasp work, microduck_rl branch static-grasp, robot/ground_grasp.py).
# MuJoCo collides meshes by their convex hulls: the bottom-shell hull and the jaw hull fill the whole mouth cavity,
# so nothing can ever get between the beak halves. Replace them with boxes. Head-local frame of bottom_head_shell:
# x = left/right, y = DOWN, z = BACK (forward = -z). Pollen's numbers are (up u, forward f) -> pos (0, -u, -f).
def _uf(u: float, f: float) -> np.ndarray:
    return np.array([0.0, -u, -f])


_MOUTH_BOXES_HEAD = {  # name: (centre (u, f), half sizes (left, up, back))
    "head_rear_collision": ((-0.00685, 0.00175), (0.0459, 0.01005, 0.04025)),   # rear underside, f -0.0385..0.042
    "upper_beak_collision": ((-0.00525, 0.060), (0.0459, 0.00395, 0.018)),     # upper pad + shell rim, f 0.042..0.078
}
_JAW_BOX = ((-0.0134, 0.05985), (0.0440, 0.0040, 0.01785))                      # jaw plate + lower pad
BEAK_FRICTION = 1.2  # soft TPU pads


def _open_mouth(s: mujoco.MjSpec) -> None:
    head, jaw = s.body("bottom_head_shell"), s.body("jaw")
    for g in list(head.geoms) + list(jaw.geoms):
        if g.meshname in ("bottom_head_shell", "jaw") and (g.contype or g.conaffinity or g.classname.name == "collision"):
            s.delete(g)
    for name, ((u, f), size) in _MOUTH_BOXES_HEAD.items():
        head.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=_uf(u, f), size=list(size), group=3,
                      contype=1, conaffinity=1, condim=4, friction=[BEAK_FRICTION, 0.02, 0.002], rgba=[1, 0.5, 0, 0.4])
    # jaw geoms live in the jaw frame: p_jaw = Rj^T (p_head - pj), quat = conj(qj)
    pj, qj = np.array(jaw.pos, float), np.array(jaw.quat, float)
    Rj = np.zeros(9); mujoco.mju_quat2Mat(Rj, qj); Rj = Rj.reshape(3, 3)
    qc = np.zeros(4); mujoco.mju_negQuat(qc, qj)
    to_jaw = lambda ph: Rj.T @ (ph - pj)
    (u, f), size = _JAW_BOX
    jaw.add_geom(name="jaw_plate_collision", type=mujoco.mjtGeom.mjGEOM_BOX, pos=to_jaw(_uf(u, f)), quat=qc,
                 size=list(size), group=3, contype=1, conaffinity=1, condim=4,
                 friction=[BEAK_FRICTION, 0.02, 0.002], rgba=[1, 0.5, 0, 0.4])
    head.add_site(name="lip_up", pos=_uf(-0.0092, 0.0770), group=4)
    head.add_site(name="pad_up", pos=_uf(-0.0092, 0.0680), group=4)
    jaw.add_site(name="lip_low", pos=to_jaw(_uf(-0.0134, 0.0777)), group=4)
    jaw.add_site(name="pad_low", pos=to_jaw(_uf(-0.0094, 0.0680)), group=4)
    jaw.add_site(name="jaw_tip_bottom", pos=to_jaw(_uf(-0.0174, 0.0777)), group=4)


def _head_spec(open_mouth: bool = False) -> mujoco.MjSpec:
    s = _duck()
    keep = set(HEAD_JOINTS)
    for act in list(s.actuators):
        if act.target not in keep:
            s.delete(act)
    cg = s.body("cable_guide")
    cg.pos = [0, 0, 0]
    if open_mouth:
        _open_mouth(s)
    _name_collision_geoms(s)
    return s


THIGH_BOX_R = 0.02


def _name_collision_geoms(s: mujoco.MjSpec) -> None:
    """Give every unnamed colliding geom a name (<body>_collision[_k]) in the CHILD spec, before attaching:
    mjlab's CollisionCfg selects geoms by name, and renaming in the assembled spec corrupts its lookup."""
    for b in s.bodies:
        k = 0
        for g in b.geoms:
            if not g.name and (g.contype or g.conaffinity or (g.classname and g.classname.name == "collision")):
                g.name = f"{b.name}_collision" + (f"_{k}" if k else "")
                k += 1


def _box(body, name, size, pos, mass, rgba, collide=False):
    return body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size), pos=list(pos), mass=mass,
        rgba=rgba, group=2 if not collide else 3, contype=1 if collide else 0, conaffinity=1 if collide else 0,
    )



# ---- tandem layout : a whole Micro Duck in front, a headless one behind, both facing
# forward, joined by the printed spine (spine.py). Everything on the torso comes from the duck's own trunk: same
# meshes, same mass and inertia (Pollen's numbers, which include battery, boards, IMU board, shells, hip-yaw
# servos and bearings), placed twice.
DUCK_TRUNK_INERTIAL = dict(pos=(-0.0199039, -1.87539e-05, 0.00353488), mass=0.220155,
                           full=(0.000151422, 0.000174952, 0.000136139, -1.23775e-07, -2.9212e-05, 7.2612e-08))
DUCK_IMU_POS = (-0.0297971, 0.017552, 0.031)  # duck site "imu" (the imu_to_dxl board) in the trunk frame
DUCK_NECK_POS = (0.0271439, 0.0145, 0.0325)  # duck body "cable_guide" in the trunk frame
# collision boxes in the duck trunk frame (m): shell body, battery (hangs below the shells, behind the hips)
DUCK_SHELL_BOX = ((-0.0445, -0.0318, -0.0014), (0.0215, 0.0318, 0.0410))
DUCK_BATTERY_BOX = ((-0.0457, -0.0193, -0.0431), (-0.0239, 0.0193, 0.0280))


def _inertia_matrix(full):
    ixx, iyy, izz, ixy, ixz, iyz = full
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


def _coat_boxes(mesh) -> dict:
    """Collision boxes (mm, torso frame) that follow the v9 coat: full height between the leg arches
    (waist, nose, tail), above the arch tops over the hips, and only beside the neck opening over the
    front duck so the neck and head keep their free swing. Extents are read from the coat mesh."""
    from microdog.robot import spine as sp

    V = mesh.vertices
    x_lo, x_hi = V[:, 0].min(), V[:, 0].max()
    arch = {ax: (ax - w, ax + w, top) for ax, top, w in sp.HEM_ARCH}
    f0, f1, ftop = arch[max(arch)]
    r0, r1, rtop = arch[min(arch)]
    ny = sp.NECK_SLOT_Y

    def ext(x0, x1, ymin=0.0):
        s = V[(V[:, 0] >= x0) & (V[:, 0] <= x1) & (np.abs(V[:, 1]) >= ymin)]
        return np.abs(s[:, 1]).max(), s[:, 2].max()

    fa0, fa1, fatop, framp = sp.FRONT_ARCH
    wx1 = fa0 - framp / 2  # waist box stops where the front arch starts rising
    boxes = {}
    ra0, ra1, ratop, rramp = sp.REAR_ARCH  # v11: flat-topped arch over the rear legs
    ha0, ha1, hatop, hramp, hrampf = sp.REAR_HAUNCH  # taller window over the rear thigh roll-out
    wx0 = ra1 + rramp / 2  # waist box starts where the rear arch has come down
    for nm, (x0, x1, z0) in {"spine_collision": (wx0, wx1, sp.HEM_Z),
                              "spine_tail_collision": (-119.0, ha0 - hramp, ratop),  # rump above the arch (box corners would overhang the rounded coat lower down)
                              "spine_haunch_collision": (ha0 - hramp, ha1 + hrampf, hatop),
                              "spine_hips_collision": (ha1 + hrampf, wx0, ratop),
                              "spine_shoulder_collision": (wx1, sp.NECK_SLOT_X, fatop)}.items():
        y, z = ext(x0, x1)
        boxes[nm] = ((x0, -y, z0), (x1, y, z))
    for side, sgn in (("left", 1), ("right", -1)):  # beside the neck opening, over the front duck and nose
        y, z = ext(sp.NECK_SLOT_X, x_hi, ny)
        y0, y1 = sorted((sgn * ny, sgn * y))
        boxes[f"spine_chest_{side}_collision"] = ((sp.NECK_SLOT_X, y0, fatop), (x_hi, y1, z))
    return boxes


def _tandem_torso(spec: mujoco.MjSpec, torso) -> None:
    from microdog.robot import spine as sp

    duck = _duck()
    tb = duck.body("trunk_base")
    trunks = {"front": np.array([sp.FRONT_X, 0, sp.TRUNK_Z]) / 1000, "rear": np.array([sp.REAR_X, 0, sp.TRUNK_Z]) / 1000}
    meshes = {}
    for tag, o in trunks.items():
        for g in tb.geoms:
            if g.type != mujoco.mjtGeom.mjGEOM_MESH or g.classname.name != "visual":
                continue
            if g.meshname not in meshes:
                m = duck.mesh(g.meshname)
                meshes[g.meshname] = spec.add_mesh(name=g.meshname, file=m.file)
            torso.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.meshname, pos=o + np.array(g.pos),
                           quat=list(g.quat), group=2, contype=0, conaffinity=0, mass=0,
                           rgba=list(duck.material(g.material).rgba) if g.material else [0.8, 0.8, 0.8, 1])
        for nm, (lo, hi) in (("body", DUCK_SHELL_BOX), ("battery", DUCK_BATTERY_BOX)):
            lo, hi = np.array(lo), np.array(hi)
            _box(torso, f"{tag}_{nm}_collision", (hi - lo) / 2, o + (hi + lo) / 2, 0.0, [0, 0, 0, 0], collide=True)
    # printed spine
    spine_m = sp.load_body_frame()
    spec.add_mesh(name="spine", file=str(sp.OUT / "spine_body_frame.stl"), scale=[0.001] * 3)
    torso.add_geom(name="spine", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="spine", mass=0,
                   rgba=[0.98, 0.55, 0.08, 1], group=2, contype=0, conaffinity=0)
    if sp.STYLE == "coat":
        boxes = _coat_boxes(spine_m)
    else:
        # collision: the middle body + one box per cheek band (the bounding box would swallow the hips)
        xs = [p[0] for p in sp.screw_points()]
        boxes = {"spine_collision": ((sp.BODY_X0, -sp.CHEEK_OUT, sp.BODY_ZB), (sp.BODY_X1, sp.CHEEK_OUT, sp.BODY_ZT))}
        for nm, sgn in (("spine_left_collision", 1), ("spine_right_collision", -1)):
            y0, y1 = sorted((sgn * sp.CHEEK_IN, sgn * sp.CHEEK_OUT))
            boxes[nm] = ((min(xs) - 5, y0, sp.BAND_Z0), (max(xs) + 5, y1, sp.TOP_Z))
    for nm, (lo, hi) in boxes.items():
        lo, hi = np.array(lo) / 1000, np.array(hi) / 1000
        _box(torso, nm, (hi - lo) / 2, (hi + lo) / 2, 0.0, [0, 0, 0, 0], collide=True)
    # one explicit inertial for the whole rigid torso: 2 duck trunks + spine
    parts = []
    for o in trunks.values():
        parts.append((DUCK_TRUNK_INERTIAL["mass"], o + np.array(DUCK_TRUNK_INERTIAL["pos"]),
                      _inertia_matrix(DUCK_TRUNK_INERTIAL["full"])))
    ms = spine_m.volume * sp.PLA_KG_PER_MM3
    parts.append((ms, spine_m.center_mass / 1000, spine_m.moment_inertia / spine_m.volume * ms * 1e-6))
    M = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / M
    inertia = np.zeros((3, 3))
    for mi, ci, Ii in parts:
        dlt = ci - c
        inertia += Ii + mi * (dlt @ dlt * np.eye(3) - np.outer(dlt, dlt))
    torso.explicitinertial = True
    torso.mass, torso.ipos = M, c
    torso.fullinertia = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]
    torso.add_site(name="imu", pos=list(trunks["front"] + np.array(DUCK_IMU_POS)))


def build_spec(ankle: bool = True, skates: tuple[str, ...] = (), open_mouth: bool = False) -> mujoco.MjSpec:
    """skates: legs that wear the Microduck's roller skates (e.g. ("FL", "FR") for the skating dog).
    open_mouth: box collisions for the beak so objects can get between its halves (grasp / fetch)."""
    spec = mujoco.MjSpec()
    spec.modelname = ("microdog" if ankle else "microdog_3dof") + ("_skate" if skates else "")
    spec.meshdir = str(MESH_DIR)
    spec.compiler.degree = False

    torso = spec.worldbody.add_body(name="torso", pos=[0, 0, 0.14])
    torso.add_freejoint(name="floating_base")

    # --- body: two duck trunks joined by the printed spine
    _tandem_torso(spec, torso)

    # --- legs
    for leg in LEG_ORDER:
        side = LEG_SIDE[leg]
        x = HIP_X if leg[0] == "F" else -HIP_X
        y = HIP_Y if side == "left" else -HIP_Y
        frame = torso.add_frame(pos=[x, y, HIP_Z], quat=QUAT_DUCK_YAW2ROLL)
        child = _leg_spec(side, ankle, skate=leg in skates)
        frame.attach_body(child.body(DUCK_YAW2ROLL[side]), f"{leg}_", "")

    # --- head
    from microdog.robot import spine as sp

    neck = np.array([sp.FRONT_X, 0, sp.TRUNK_Z]) / 1000 + np.array(DUCK_NECK_POS)
    hframe = torso.add_frame(pos=list(neck))
    hframe.attach_body(_head_spec(open_mouth).body("cable_guide"), "head_", "")

    # --- names: FL_left_knee -> FL_knee, head_neck_pitch -> neck_pitch, ...
    def rename(n: str) -> str:
        for leg in LEG_ORDER:
            for side in ("left_", "right_"):
                if n.startswith(f"{leg}_{side}"):
                    return f"{leg}_" + n[len(f"{leg}_{side}"):]
        if n.startswith("head_") and n[5:] in HEAD_JOINTS + ("mouth_tip", "head_camera", "imu_head", "tof"):
            return n[5:]
        return n

    for coll in (spec.joints, spec.actuators, spec.sites, spec.geoms):
        for el in coll:
            if el.name:
                el.name = rename(el.name)
    for act in spec.actuators:
        act.target = rename(act.target)

    # leg brackets sit against the chassis floor: not a contact
    for leg in LEG_ORDER:
        side = LEG_SIDE[leg]
        spec.add_exclude(bodyname1="torso", bodyname2=f"{leg}_{DUCK_YAW2ROLL[side]}")
        spec.add_exclude(bodyname1="torso", bodyname2=f"{leg}_{'hip_l' if side == 'left' else 'hip_l_2'}")
    spec.add_exclude(bodyname1="torso", bodyname2="head_neck_pitch")
    if open_mouth:  # the jaw's side arms sit right under the yaw bearing and the neck bracket
        for other in ("head_yaw_bearing_surface", "head_neck_pitch"):
            spec.add_exclude(bodyname1="head_jaw", bodyname2=other)

    for name, typ, obj, objname in (
        ("orientation", mujoco.mjtSensor.mjSENS_FRAMEQUAT, mujoco.mjtObj.mjOBJ_SITE, "imu"),
        ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO, mujoco.mjtObj.mjOBJ_SITE, "imu"),
        ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER, mujoco.mjtObj.mjOBJ_SITE, "imu"),
        ("imu_accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER, mujoco.mjtObj.mjOBJ_SITE, "imu"),
        ("root_angmom", mujoco.mjtSensor.mjSENS_SUBTREEANGMOM, mujoco.mjtObj.mjOBJ_BODY, "torso"),
    ):
        spec.add_sensor(name=name, type=typ, objtype=obj, objname=objname)
    return spec


WHEEL_ARMATURE = 2e-6


def _round_tires(spec: mujoco.MjSpec) -> None:
    """Skate tires collide as true cylinders. The CAD tire's convex hull (maxhullvert 64) is a ~32-gon: it rests on a
    3 mm flat facet and needs ~10% of the robot's weight as a push to tip over each edge, so the skates barely roll
    (measured: a 0.5 N push did not move the glide pose; a 0.3 m/s glide stopped within 0.5 s)."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    for g in list(spec.geoms):
        if not g.name.endswith("_mesh") or "tire_" not in g.name:
            continue
        gi = m.geom(g.name).id
        mid, b = m.geom_dataid[gi], m.geom_bodyid[gi]
        vs = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = d.geom_xpos[gi] + vs @ d.geom_xmat[gi].reshape(3, 3).T
        loc = (w - d.xpos[b]) @ d.xmat[b].reshape(3, 3)          # wheel-body frame
        ax = m.jnt_axis[[j for j in range(m.njnt) if m.jnt_bodyid[j] == b][0]]
        ax = ax / np.linalg.norm(ax)
        c = 0.5 * (loc.max(0) + loc.min(0))
        along = (loc - c) @ ax
        r = float(np.max(np.linalg.norm((loc - c) - np.outer(along, ax), axis=1)))
        c = c + ax * 0.5 * (along.max() + along.min())
        half = float(0.5 * (along.max() - along.min()))
        qz = np.zeros(4)
        mujoco.mju_quatZ2Vec(qz, ax)                                  # cylinder axis (local z) -> wheel axis
        body, name = g.parent, g.name[: -len("_mesh")]
        props = dict(contype=g.contype, conaffinity=g.conaffinity, condim=g.condim, friction=list(g.friction),
                     group=g.group, rgba=list(g.rgba))
        # keep the mesh geom (visual only) under its own name: deleting or renaming a geom leaves a stale name
        # lookup in MjSpec, and spec.geom(name) (used by mjlab's CollisionCfg) then returns the OLD geom
        g.contype = g.conaffinity = 0
        g.group = 3
        for j in body.joints:  # the XML's 1e-4 armature = 0.44 kg of fake mass per wheel at r 15 mm; a 7 g
            j.armature = WHEEL_ARMATURE  # wheel + bearing is ~2e-6 (measured: 1e-4 halves a glide in 0.5 s)
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, half, 0], pos=c, quat=qz,
                      mass=0, **props)


def get_spec() -> mujoco.MjSpec:
    return build_spec(ankle=True)


def get_spec_grasp() -> mujoco.MjSpec:
    return build_spec(ankle=True, open_mouth=True)


def xml_paths(ankle: bool = True) -> tuple[Path, Path]:
    tag = "" if ankle else "_3dof"
    return HERE / f"microdog{tag}.xml", HERE / f"scene{tag}.xml"


SCENE_TEMPLATE = """<mujoco model="{name}_scene">
  <include file="{robot}"/>
  <statistic center="0 0 0.1" extent="0.5"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="140" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4"
      rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
{keyframes}
</mujoco>
"""


def write_xml(ankle: bool = True, keyframes: dict[str, tuple[list[float], list[float]]] | None = None) -> None:
    spec = build_spec(ankle)
    spec.compile()
    robot_xml, scene_xml = xml_paths(ankle)
    robot_xml.write_text(spec.to_xml())
    keys = ""
    if keyframes:
        fmt = lambda xs: " ".join(f"{x:.6g}" for x in xs)
        keys = "  <keyframe>\n" + "".join(
            f'    <key name="{k}" qpos="{fmt(q)}" ctrl="{fmt(c)}"/>\n' for k, (q, c) in keyframes.items()
        ) + "  </keyframe>"
    scene_xml.write_text(SCENE_TEMPLATE.format(name=spec.modelname, robot=robot_xml.name, keyframes=keys))
    print(f"wrote {robot_xml}\nwrote {scene_xml}")


# Poses (torso centre height m, nose-down pitch deg, head joints). Heights were
# picked with microdog.robot.check: STAND has the knees bent ~60 deg (room to
# push and to absorb), CROUCH is the knee limit, BOW is the pick-up posture that
# puts the beak tip on the floor ~10 cm ahead of the front feet.
STAND_H = {True: 0.100, False: 0.090}
CROUCH_H = {True: 0.080, False: 0.075}
BOW = {True: (0.110, 20.0), False: (0.090, 27.0)}  # tandem: (0.105, 27) put the beak 4 mm into the floor; head shell clear at (0.110, 20)
# Dog sit: rear legs folded, front legs nearly straight, nose up. Swept with BAM
# servos: holds 23 deg nose-up, 4 feet down, 25% servo load.
SIT = {True: (0.105, -24.0), False: (0.090, -24.0)}
HEAD_HOME = {"neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0, "mouth": 0.0}
HEAD_BOW = {"neck_pitch": -1.5708, "head_pitch": -0.13, "head_yaw": 0.0, "head_roll": 0.0, "mouth": 0.35}


def keyframe_poses(model: mujoco.MjModel, ankle: bool = True) -> dict[str, np.ndarray]:
    from microdog.robot.poses import solve_pose

    h, pitch = BOW[ankle]
    return {
        "STAND": solve_pose(model, STAND_H[ankle], ankle=ankle, head=HEAD_HOME),
        "CROUCH": solve_pose(model, CROUCH_H[ankle], ankle=ankle, head=HEAD_HOME),
        "BOW": solve_pose(model, h, ankle=ankle, head=HEAD_BOW, pitch=np.radians(pitch)),
        "SIT": solve_pose(model, SIT[ankle][0], ankle=ankle, head=HEAD_HOME, pitch=np.radians(SIT[ankle][1])),
    }


def default_joint_pos(ankle: bool = True) -> dict[str, float]:
    """Joint name -> STAND angle (the policy's action offset origin)."""
    model = build_spec(ankle).compile()
    q = keyframe_poses(model, ankle)["STAND"]
    return {model.joint(j).name: float(q[model.jnt_qposadr[j]]) for j in range(1, model.njnt)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ankle", action="store_true")
    a = ap.parse_args()
    ankle = not a.no_ankle
    model = build_spec(ankle).compile()
    keys = {}
    for name, q in keyframe_poses(model, ankle).items():
        ctrl = [q[model.jnt_qposadr[model.actuator_trnid[i, 0]]] for i in range(model.nu)]
        keys[name] = (list(q), ctrl)
    write_xml(ankle, keys)
