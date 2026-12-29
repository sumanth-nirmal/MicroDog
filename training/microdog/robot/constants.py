"""mjlab robot config for MicroDog (actuators, collisions, home pose)."""

from __future__ import annotations


from pathlib import Path

import mujoco

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

# Pollen's BAM servo model (XL330, voltage-controlled, load-dependent friction,
# per-env battery voltage + sag, 15-30 ms command delay). Reused unchanged.
from mjlab_microduck.actuator import FrictionDRBamActuatorCfg

from microdog.robot.build import HEAD_JOINTS, LEG_ORDER, STAND_H, default_joint_pos, get_spec, get_spec_grasp

FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in LEG_ORDER)
FOOT_SITES = tuple(f"{leg}_foot" for leg in LEG_ORDER)
LEG_JOINTS_EXPR = r"^(FL|FR|RL|RR)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)$"
HEAD_JOINTS_EXPR = "^(" + "|".join(HEAD_JOINTS) + ")$"
STAND_Z = STAND_H[True]

# Production Microduck servo mix: metal-gear XL330-M288-T on hip_pitch, knee
# and neck_pitch, plastic-gear XL330 elsewhere. Same here, per leg.
METAL_GEAR_JOINTS_EXPR = r"(FL|FR|RL|RR)_(hip_pitch|knee)|neck_pitch"

ACTUATORS = FrictionDRBamActuatorCfg(
    motor_name="xl330",
    model="m6",
    per_joint_motors=((METAL_GEAR_JOINTS_EXPR, "xl330m288t-MG"),),
    target_names_expr=(LEG_JOINTS_EXPR, HEAD_JOINTS_EXPR),
    kp_fw=200.0,  # same firmware P gain as the Microduck
    vin_range=(6.5, 8.2),  # one 2S pack, empty .. full, + load sag
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=6.0,
    delay_min_lag=3,  # 3-6 physics steps = 15-30 ms command latency
    delay_max_lag=6,
)

HOME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, STAND_Z),
    joint_pos={f"^{k}$": v for k, v in default_joint_pos(ankle=True).items()},
    joint_vel={".*": 0.0},
)

FOOT_COLLISION = CollisionCfg(
    geom_names_expr=FOOT_GEOMS,
    condim=3,
    priority=1,
    friction=(1.0,),
)

# Tandem body: legs, head, rails, batteries and both duck shells collide with each other and with the ground
# (parts thread: legs reach the rails at |hip_pitch| >= 1.0, head limited by the front duck's shell, the rear
# battery is 4 mm off the floor in SIT). Geom names come from build._name_collision_geoms.
BODY_COLLISION = CollisionCfg(
    geom_names_expr=(
        r"^(FL|FR|RL|RR)_(hip_l|hip_l_2|leg_left|leg_right)_collision$",
        r"^(front|rear)_(body|battery)_collision$",
        r"^(spine|coat)\w*_collision\w*$",
        r"^head_(bottom_head_shell|jaw)_collision(_\d+)?$",
    ),
    condim=3,
    friction=(0.6,),
    disable_other_geoms=False,
)


# Open-mouth head: its bottom-shell hull fills the mouth (why build._open_mouth adds beak boxes), so it must stay
# off; the head collides through BEAK_COLLISION's boxes only.
BODY_COLLISION_GRASP = CollisionCfg(
    geom_names_expr=BODY_COLLISION.geom_names_expr[:3], condim=3, friction=(0.6,), disable_other_geoms=False,
)


def get_microdog_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_spec,
        init_state=HOME,
        collisions=(FOOT_COLLISION, BODY_COLLISION),
        articulation=EntityArticulationInfoCfg(
            actuators=(ACTUATORS,),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


# Beak boxes of the open-mouth head (build._open_mouth). Named geoms outside a CollisionCfg get their collisions
# switched off by mjlab, so they need their own cfg; disable_other_geoms=False keeps FOOT_COLLISION's choices.
BEAK_COLLISION = CollisionCfg(
    geom_names_expr=("head_head_rear_collision", "head_upper_beak_collision", "head_jaw_plate_collision"),
    condim=4,
    friction=(1.2, 0.02, 0.002),
    disable_other_geoms=False,
)


def get_microdog_grasp_robot_cfg() -> EntityCfg:
    """MicroDog with an opening beak (grasp / fetch)."""
    cfg = get_microdog_robot_cfg()
    cfg.spec_fn = get_spec_grasp
    cfg.collisions = (FOOT_COLLISION, BODY_COLLISION_GRASP, BEAK_COLLISION)
    return cfg


# ---- Skate dog: the Microduck's roller skates on the front legs, rear legs bare (kick + glide).
SKATE_LEGS = ("FL", "FR")
SKATE_STAND_H = 0.11  # torso height; the skates' tires sit 23.7 mm below a bare sole
REAR_FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in LEG_ORDER if leg not in SKATE_LEGS)
REAR_FOOT_SITES = tuple(f"{leg}_foot" for leg in LEG_ORDER if leg not in SKATE_LEGS)
TIRE_GEOMS = tuple(f"{leg}_tire_{p}" for leg in SKATE_LEGS for p in ("front", "rear"))
NON_WHEEL_JOINTS_EXPR = r"^(?!.*wheel).*$"  # obs: no wheel encoders on the robot

REAR_FOOT_COLLISION = CollisionCfg(geom_names_expr=REAR_FOOT_GEOMS, condim=3, priority=1, friction=(1.0,))
TIRE_COLLISION = CollisionCfg(  # build._round_tires: true cylinders, so they roll (the CAD hull barely did)
    geom_names_expr=tuple(f"{g}$" for g in TIRE_GEOMS),  # $: names are regexes, matched from the start
    # Rolling resistance + pivot scrub. Rolling coefficient in m = Crr 0.015 x 15 mm radius (small soft
    # wheels on a hard floor ~0.01-0.02); pivot = 2 mm contact patch. condim 3 had neither: glides lasted too long.
    condim=6, friction=(1.0, 0.002, 0.000225), priority=1, disable_other_geoms=False
)


def get_spec_skate():
    from microdog.robot.build import build_spec

    return build_spec(ankle=True, skates=SKATE_LEGS)


def skate_default_joint_pos() -> dict[str, float]:
    """Skate stand: all four 'feet' down (front on the skates), torso level at SKATE_STAND_H."""
    from microdog.robot.build import HEAD_HOME
    from microdog.robot.poses import solve_pose

    m = get_spec_skate().compile()
    q = solve_pose(m, SKATE_STAND_H, ankle=True, head=HEAD_HOME)
    return {m.joint(j).name: float(q[m.jnt_qposadr[j]]) for j in range(1, m.njnt)}


# Glide pose (skate v2): front feet 3 cm under the chest, torso 16 deg nose-down, rear legs tucked up behind,
# neck forward as a counterweight. Held by the BAM servos (with the sag
# compensation a policy learns) the rear feet never touch and a 0.3 m/s coast keeps 0.28 m/s after 2 s.
SKATE_GLIDE_POSE = Path(__file__).with_name("skate_glide_pose.json")  # joints by name


def skate_glide_pose() -> tuple[dict[str, float], tuple, tuple]:
    import json

    d = json.load(open(SKATE_GLIDE_POSE))
    names = [j.name for j in get_spec_skate().joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    joints = {n: float(d["joints"].get(n, 0.0)) for n in names}  # hip_yaw (not in the no-yaw pose) = 0
    return joints, tuple(d["root"][:3]), tuple(d["root"][3:7])


def get_microdog_skate_robot_cfg(glide: bool = False, servo_stops: bool = False) -> EntityCfg:
    """glide=False: v1, skate stand (all four down). glide=True: v2, the glide pose is home."""
    cfg = get_microdog_robot_cfg()
    cfg.spec_fn = (lambda: get_spec_skate_servo()) if servo_stops else get_spec_skate
    cfg.collisions = (REAR_FOOT_COLLISION, BODY_COLLISION, TIRE_COLLISION)
    if glide:
        joints, pos, rot = skate_glide_pose()
        pos = (0.0, 0.0, pos[2] + 0.003)
    else:
        joints, pos, rot = skate_default_joint_pos(), (0.0, 0.0, SKATE_STAND_H), (1.0, 0.0, 0.0, 0.0)
    cfg.init_state = EntityCfg.InitialStateCfg(
        pos=pos, rot=rot, joint_pos={f"^{k}$": v for k, v in joints.items()}, joint_vel={".*": 0.0},
    )
    return cfg


# Servo-held limits (skate v3). Pollen's Microduck software clamps every servo target to the joint range; the
# XL330s have no mechanical stop there. So in sim: targets clamped to the real range (action clip), and the rigid
# MuJoCo stop moved SERVO_STOP_MARGIN beyond it, so a held pose is carried by the servo (which sags under load),
# never by a free rigid stop (v2 rested its front hip/knee on the stop 87% of the time).
SERVO_STOP_MARGIN = 0.5


def leg_servo_ranges() -> dict[str, tuple[float, float]]:
    """Real (software-clamped) range of each leg joint, for the action clip that stands in for the servo clamp."""
    import re

    m = get_spec_skate().compile()
    return {f"^{m.joint(j).name}$": (float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1]))
            for j in range(m.njnt) if re.match(LEG_JOINTS_EXPR, m.joint(j).name)}


def get_spec_skate_servo():
    import re

    s = get_spec_skate()
    for j in s.joints:
        if re.match(LEG_JOINTS_EXPR, j.name.split("/")[-1]):
            j.range = [j.range[0] - SERVO_STOP_MARGIN, j.range[1] + SERVO_STOP_MARGIN]
    return s


# Joint clamps beyond the servo range. The sim applies them as an action clip; the real
# runtime / export MUST apply the same (radians, mirrored: FL/RL +, FR/RR -).
SKATE_V19_CLAMPS = {"RL_knee": (-1.5708, 0.8), "RR_knee": (-0.8, 1.5708), "FL_hip_pitch": (-1.5708, 1.3), "FR_hip_pitch": (-1.3, 1.5708), "head_yaw": (-0.1, 0.1)}
# Steering by angled kicks: the clamps above + rear hip yaw +-0.35; runtime/export must also use the rear-yaw action scale 0.3.
SKATE_V20_CLAMPS = {**SKATE_V19_CLAMPS, "RL_hip_yaw": (-0.35, 0.35), "RR_hip_yaw": (-0.35, 0.35)}
SKATE_V20_REAR_YAW_ACTION_SCALE = 0.3
# The released skate policy. Usable command range: vx 0.3-1.0 m/s,
# turn |wz| <= 0.3 rad/s (it reaches ~+0.37/-0.27 at 0.7 m/s, ~0.1 at 0.4). Runtime clamps: SKATE_V20_CLAMPS, rear-yaw scale 0.3, head_yaw +-0.1.
SKATE_V20_COMMAND_RANGE = {"lin_vel_x": (0.3, 1.0), "ang_vel_z": (-0.3, 0.3)}
