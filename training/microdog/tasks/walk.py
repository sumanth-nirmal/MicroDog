"""MicroDog velocity-tracking (walking) task for mjlab + rsl_rl PPO.

Built on mjlab's generic velocity recipe (the one Unitree Go1 uses), with the
Microduck's sim2real stack bolted on: BAM servo model, command latency, IMU
mounting error, encoder bias, friction / mass / CoM randomization, pushes.

Policy:   50 Hz (physics 200 Hz, decimation 4), 20 actions = joint targets as
          offsets from the stand pose: 16 leg joints (x 0.5) + neck_pitch,
          head_pitch, head_yaw, head_roll (x 1.0). The beak is held closed.
Commands: walk (vx, vy, yaw rate) + look (4 head-joint offsets from home),
          both resampled every few seconds, so it learns to walk while looking
          around: the head is 0.3 kg, a quarter of the robot, so moving it
          shifts the balance and the legs have to compensate.
Actor:    IMU gyro + gravity direction, 21 joint pos (biased) + vel, last
          action, walk command, look command
          -> 3 + 3 + 21 + 21 + 20 + 3 + 4 = 75  (+4 joints / +4 actions for the hip-yaw servos)
Critic:   actor obs (clean) + true base linear velocity + per-foot contact,
          air time, height, contact force (privileged, sim-only).
Ground:   Flat task = flat floor. Rough task = the Microduck's own rough-ground
          mix (steps up to 1.5 cm, bumpy 1 cm tiles, gentle slopes), harder rows
          unlocked as the robot gets good (terrain curriculum).
"""

from __future__ import annotations

import math
import os
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.tasks import mdp as duck_mdp  # BAM events, IMU DR, curricula, NaN guard
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (  # the duck's rough ground, reused as is
    MICRODUCK_ROUGH_TERRAINS_CFG,
    _soften_terrain_contacts,
)

from microdog.robot.constants import (
    FOOT_GEOMS,
    FOOT_SITES,
    LEG_JOINTS_EXPR,
    get_microdog_robot_cfg,
)
from microdog.tasks import mdp as qh_mdp

STEPS = 24  # env steps per PPO iteration (num_steps_per_env); curricula count env steps

# ---- tunables -------------------------------------------------------------
# Hip yaw held straight (servo holds 0) in walking / running / pick: they turn like a dog, by stepping (old no-yaw
# body turned 1 rad/s in place). The yaw servos are for the skate's front-skate steering. Actions stay 25-wide.
WALK_LOCK_YAW = True
ACTION_SCALE = 0.5  # rad of leg target offset per unit action (duck biped uses 1.0)
HEAD_ACTION_SCALE = 1.0  # head joints need bigger offsets to look around
LOOK_JOINTS_EXPR = r"^(neck_pitch|head_pitch|head_yaw|head_roll)$"
MOUTH_EXPR = r"^mouth$"
LOOK_RESAMPLE_S = (2.0, 5.0)  # a new place to look every 2-5 s
# look command = offsets from the home head pose, (neck_pitch, head_pitch, head_yaw, head_roll),
# widened over training. Final: nod +/-23 deg, tilt +/-34 deg, turn +/-86 deg, roll +/-14 deg.
LOOK_STAGES = [
    (0, ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))),
    (400, ((-0.15, 0.15), (-0.2, 0.2), (-0.4, 0.4), (-0.06, 0.06))),
    (800, ((-0.3, 0.3), (-0.4, 0.4), (-0.9, 0.9), (-0.15, 0.15))),
    (1200, ((-0.4, 0.4), (-0.6, 0.6), (-1.5, 1.5), (-0.25, 0.25))),
]
LIN_VEL_X = (-0.3, 0.4)  # m/s, final command ranges (a ~10 cm tall robot)
LIN_VEL_Y = (-0.2, 0.2)
ANG_VEL_Z = (-1.0, 1.0)  # rad/s
FOOT_TARGET_HEIGHT = 0.02  # m swing height (duck lifts its feet 1-2 cm)
PUSH_VEL = (-0.3, 0.3)  # m/s velocity kicks every 3-6 s
IMU_MISALIGN_DEG = 6.0
ENCODER_BIAS = (-0.015, 0.015)  # rad
FOOT_FRICTION = (0.5, 1.3)
SERVO_FRICTION_SCALE = (0.8, 1.2)
ARMATURE_SCALE = (0.9, 1.1)
TRUNK_BODIES = ("torso",)  # chassis: battery + boards + shell
TRUNK_COM_OFFSET = 0.008  # m
TRUNK_MASS_SCALE = (0.9, 1.1)


RUN_VEL_X = (-0.3, 0.7)  # run task: forward commands widened to 0.7 m/s


def leg_action_scale(lock_yaw: bool, front_yaw: bool = False) -> dict:
    """Leg action scales; hip_yaw 0 (locked at its default) when lock_yaw, except the front legs when front_yaw."""
    sc = {r"^(FL|FR|RL|RR)_(hip_roll|hip_pitch|knee|ankle)$": ACTION_SCALE}
    if lock_yaw and front_yaw:
        sc |= {r"^(FL|FR)_hip_yaw$": ACTION_SCALE, r"^(RL|RR)_hip_yaw$": 0.0}
    else:
        sc |= {r"^(FL|FR|RL|RR)_hip_yaw$": 0.0 if lock_yaw else ACTION_SCALE}
    return sc


def microdog_walk_env_cfg(play: bool = False, rough: bool = False, run: bool = False,
                          recipe: str = "loose,air") -> ManagerBasedRlEnvCfg:
    """run=True: the RUN task, fine-tuned from a walking checkpoint: forward speed
    commands widened from 0.4 to 0.7 m/s over 600 iterations (no flight phase:
    the XL330s are too slow to hop, so 'run' = a fast trot)."""
    cfg = make_velocity_env_cfg()

    # ---- scene: robot, ground, sensors
    cfg.scene.entities = {"robot": get_microdog_robot_cfg()}
    cfg.sim.nconmax = 64
    cfg.sim.njmax = 600
    if rough:
        # the duck's rough ground: 1.5 cm steps, 1 cm bumpy tiles, 2-6 deg slopes
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = deepcopy(MICRODUCK_ROUGH_TERRAINS_CFG)
        cfg.scene.spec_fn = _soften_terrain_contacts  # box edges -> softer contacts (no NaN)
        cfg.sim.nconmax = 200
        cfg.sim.mujoco.iterations = 30
        cfg.sim.mujoco.ls_iterations = 50
        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5
    else:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None

    feet_contact = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern="^(" + "|".join(FOOT_GEOMS) + ")$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="torso", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="torso", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    foot_height_scan = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES),
        pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )
    cfg.scene.sensors = (feet_contact, self_collision, foot_height_scan)

    cfg.viewer.body_name = "torso"
    cfg.viewer.distance = 0.8
    cfg.viewer.elevation = -15.0

    # ---- actions: leg joints + 4 head joints (the beak stays closed)
    act = cfg.actions["joint_pos"]
    assert isinstance(act, JointPositionActionCfg)
    act.actuator_names = (LEG_JOINTS_EXPR, LOOK_JOINTS_EXPR)
    act.scale = leg_action_scale(lock_yaw=WALK_LOCK_YAW) | {LOOK_JOINTS_EXPR: HEAD_ACTION_SCALE}

    # ---- observations
    actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
    for grp in (actor, critic):
        grp.pop("height_scan", None)
    actor.pop("base_lin_vel")  # no velocity sensor on the robot: critic-only
    critic["base_lin_vel"] = ObservationTermCfg(func=mdp.base_lin_vel)
    for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        actor[name] = deepcopy(actor[name])
        critic[name] = deepcopy(critic[name])
    # IMU mounting error (same random rotation for gyro + gravity), 0-20 ms lag
    actor["base_ang_vel"].func = duck_mdp.base_ang_vel_imu_misaligned
    actor["base_ang_vel"].params = {"max_angle_deg": IMU_MISALIGN_DEG}
    actor["projected_gravity"].func = duck_mdp.projected_gravity_imu_misaligned
    actor["projected_gravity"].params = {"max_angle_deg": IMU_MISALIGN_DEG}
    for name in ("base_ang_vel", "projected_gravity"):
        actor[name].delay_min_lag, actor[name].delay_max_lag, actor[name].delay_update_period = 0, 1, 64
    actor["base_ang_vel"].noise = Unoise(n_min=-0.05, n_max=0.05)
    actor["projected_gravity"].noise = Unoise(n_min=-0.02, n_max=0.02)
    actor["joint_pos"].noise = Unoise(n_min=-0.005, n_max=0.005)
    actor["joint_vel"].noise = Unoise(n_min=-0.3, n_max=0.3)
    # Dynamixel present_velocity is ~1 control period old
    actor["joint_vel"].delay_min_lag = actor["joint_vel"].delay_max_lag = 1
    actor["joint_vel"].delay_update_period = 0
    # the actor reads encoders with a per-robot calibration offset; critic sees truth
    actor["joint_pos"].params = {**actor["joint_pos"].params, "biased": True}
    for term, safe in (
        ("foot_contact_forces", duck_mdp.foot_contact_forces_safe),
        ("foot_height", duck_mdp.foot_height_safe),
        ("foot_air_time", duck_mdp.foot_air_time_safe),
    ):
        critic[term].func = safe

    # ---- commands
    twist = deepcopy(cfg.commands["twist"])
    twist.rel_standing_envs = 0.05
    twist.rel_heading_envs = 0.0
    twist.ranges.lin_vel_x = LIN_VEL_X
    twist.ranges.lin_vel_y = LIN_VEL_Y
    twist.ranges.ang_vel_z = ANG_VEL_Z
    twist.viz.z_offset = 0.3
    cfg.commands["twist"] = duck_mdp.VelocityCommandCommandOnlyCfg(**vars(twist))
    cfg.commands["twist"].rel_turn_in_place_envs = 0.15
    # look command (the duck's head_pose command): where to point the head
    cfg.commands["head_pose"] = duck_mdp.UniformPoseCommandCfg(
        resampling_time_range=LOOK_RESAMPLE_S, ranges=LOOK_STAGES[0][1], zero_command_prob=0.2
    )
    for grp in (actor, critic):
        grp["head_command"] = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "head_pose"})

    # ---- events (resets + domain randomization)
    ev = cfg.events
    ev["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
    ev["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
    ev["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(LEG_JOINTS_EXPR,))
    ev["hold_mouth"] = EventTermCfg(
        func=qh_mdp.hold_joints_at_default,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(MOUTH_EXPR,))},
    )
    ev["expand_bam_friction_fields"] = EventTermCfg(func=duck_mdp.expand_bam_friction_fields, mode="startup")
    ev["reset_action_history"] = EventTermCfg(func=duck_mdp.reset_action_history, mode="reset")
    ev["push_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 6.0),
        params={"velocity_range": {"x": PUSH_VEL, "y": PUSH_VEL}},
    )
    ev["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
    ev["foot_friction"].params["ranges"] = FOOT_FRICTION
    ev["encoder_bias"].params["bias_range"] = ENCODER_BIAS
    ev["base_com"].params["asset_cfg"].body_names = TRUNK_BODIES
    c = TRUNK_COM_OFFSET
    ev["base_com"].params["ranges"] = {0: (-c, c), 1: (-c, c), 2: (-c / 2, c / 2)}
    ev["trunk_mass_inertia"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TRUNK_BODIES),
            "alpha_range": (math.log(TRUNK_MASS_SCALE[0]) / 2, math.log(TRUNK_MASS_SCALE[1]) / 2),
        },
    )
    ev["servo_friction"] = EventTermCfg(
        func=duck_mdp.randomize_bam_friction,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": SERVO_FRICTION_SCALE},
    )
    ev["armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(LEG_JOINTS_EXPR, LOOK_JOINTS_EXPR, MOUTH_EXPR)),
            "operation": "scale",
            "ranges": ARMATURE_SCALE,
        },
    )

    # ---- rewards
    rw = cfg.rewards
    legs = SceneEntityCfg("robot", joint_names=(LEG_JOINTS_EXPR,))
    rw["track_linear_velocity"].weight = 2.0
    rw["track_linear_velocity"].params["std"] = math.sqrt(0.02)  # v2: was 0.05 (0.1 m/s error now costs 39% of the reward, was 18%)
    rw["track_angular_velocity"].weight = 1.5
    rw["track_angular_velocity"].params["std"] = math.sqrt(0.1)  # v2: was 0.3
    rw["upright"].weight = 1.0
    rw["upright"].params["asset_cfg"].body_names = ("torso",)
    rw["upright"].params["std"] = math.sqrt(0.05)
    rw["pose"].params["asset_cfg"] = legs
    rw["pose"].params["walking_threshold"] = 0.02
    rw["pose"].params["std_standing"] = {
        **({r".*hip_yaw": 0.08}), r".*hip_roll": 0.08, r".*hip_pitch": 0.15, r".*knee": 0.15, r".*ankle": 0.1,
    }
    walking = {**({r".*hip_yaw": 0.25}), r".*hip_roll": 0.3, r".*hip_pitch": 0.45, r".*knee": 0.45, r".*ankle": 0.3}
    rw["pose"].params["std_walking"] = walking
    rw["pose"].params["std_running"] = walking
    rw["body_ang_vel"].weight = -0.05
    rw["body_ang_vel"].params["asset_cfg"].body_names = ("torso",)
    rw["angular_momentum"].weight = -0.02
    # head_yaw left out: its look range would sit near the soft limit
    rw["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(LEG_JOINTS_EXPR, r"^(neck_pitch|head_pitch|head_roll)$")
    )
    # look where commanded (the duck's reward: mean over the 4 head joints of exp(-(err/0.5)^2))
    rw["look_tracking"] = RewardTermCfg(
        func=duck_mdp.head_pose_tracking, weight=1.0, params={"command_name": "head_pose", "std": 0.5}
    )
    rw["action_rate_l2"].weight = -0.05  # ramped by curriculum below
    rw["air_time"].weight = 1.0
    rw["air_time"].params.update(threshold_min=0.08, threshold_max=0.3, command_threshold=0.02)
    for name in ("foot_clearance", "foot_swing_height"):
        rw[name].params["target_height"] = FOOT_TARGET_HEIGHT
        rw[name].params["command_threshold"] = 0.02
    for name in ("foot_clearance", "foot_slip"):
        rw[name].params["asset_cfg"].site_names = FOOT_SITES
    rw["foot_slip"].weight = -0.2
    rw["foot_slip"].params["command_threshold"] = 0.02
    rw["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": self_collision.name}
    )

    # tandem body (v10, 18 Dec): 1.41 kg, 5x the old body's pitch/roll inertia, narrower stance. With the tight v2
    # tracking reward it settled on standing still (error 0.33 after 3000 it). Looser tracking + double air time
    # walks (diag_looseair: error 0.20 at 400 it, 0.16 m/s at a 0.3 command). recipe="" -> v2 recipe.
    # v11 fine-tune (from walk_v10): recipe="air,lat" = tight v2 tracking again + air 2.0 + sideways term
    # The released walk is recipe="air,lat,bal" (set in tasks/__init__.py). The other skills build on the plain one.
    _diag = recipe
    if "loose" in _diag:
        rw["track_linear_velocity"].params["std"] = math.sqrt(0.05)
        rw["track_angular_velocity"].params["std"] = math.sqrt(0.3)
    if "air" in _diag:
        rw["air_time"].weight = 2.0
    if "lat" in _diag:  # v11: sideways walking was half speed and drifted into a turn
        rw["track_lateral_velocity"] = RewardTermCfg(
            func=qh_mdp.track_lateral_velocity, weight=1.0, params={"command_name": "twist", "std": math.sqrt(0.01)})
    if "turn" in _diag:  # v12: v11 turned 0.70 of 1.0 rad/s in place and 0.26 of 0.6 while walking
        rw["track_angular_velocity"].weight = 3.0
    if "bal" in _diag:  # v13: SOTA-style rebalance, see "What we learned" in training/README.md
        tw = cfg.commands["twist"]
        cfg.commands["twist"] = qh_mdp.BalancedVelocityCommandCfg(
            **{k: getattr(tw, k) for k in tw.__dataclass_fields__}, mix_frac=0.25,
            bucket_log=os.path.abspath("logs_live/bucket_tracking.csv") if not play else "")
        rw["track_linear_velocity"].params["std"] = math.sqrt(0.01)   # sharper: a 13% undershoot now costs ~2x more
        rw["track_angular_velocity"].weight = 2.0
        rw["air_time"].weight = 0.5        # stepping is learned; at 2.0 it out-earned tracking (2.3 vs 1.6 per episode)
        rw["action_rate_l2"].weight = -0.1  # was -0.2 at the end of its ramp: cost 1.35/episode, the biggest brake on speed
    if "freepose" in _diag:
        rw["pose"].params["std_walking"] = {k: 3 * v for k, v in walking.items()}
        rw["pose"].params["std_running"] = rw["pose"].params["std_walking"]

    # ---- terminations
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(60.0)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=duck_mdp.robot_state_is_nan, time_out=False, params={"sensor_names": (feet_contact.name,)}
    )

    # ---- curricula (steps = iteration * 24)
    if not rough:
        cfg.curriculum.pop("terrain_levels", None)
    cfg.curriculum["look_range"] = CurriculumTermCfg(
        func=duck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [{"step": it * STEPS, "ranges": r} for it, r in LOOK_STAGES],
        },
    )
    cfg.curriculum["command_vel"] = CurriculumTermCfg(
        func=mdp.commands_vel,
        params={
            "command_name": "twist",
            "velocity_stages": [
                {"step": 0, "lin_vel_x": (-0.15, 0.2), "lin_vel_y": (-0.1, 0.1), "ang_vel_z": (-0.5, 0.5)},
                {"step": 600 * STEPS, "lin_vel_x": (-0.25, 0.3), "lin_vel_y": (-0.15, 0.15), "ang_vel_z": (-0.8, 0.8)},
                {"step": 1200 * STEPS, "lin_vel_x": LIN_VEL_X, "lin_vel_y": LIN_VEL_Y, "ang_vel_z": ANG_VEL_Z},
            ] if not run else [
                {"step": 0, "lin_vel_x": LIN_VEL_X, "lin_vel_y": LIN_VEL_Y, "ang_vel_z": ANG_VEL_Z},
                {"step": 300 * STEPS, "lin_vel_x": (-0.3, 0.55), "lin_vel_y": LIN_VEL_Y, "ang_vel_z": ANG_VEL_Z},
                {"step": 600 * STEPS, "lin_vel_x": RUN_VEL_X, "lin_vel_y": LIN_VEL_Y, "ang_vel_z": ANG_VEL_Z},
            ],
        },
    )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=duck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.05},
                {"step": 500 * STEPS, "weight": -0.1},
                {"step": 1000 * STEPS, "weight": -0.2},
                {"step": 1500 * STEPS, "weight": -0.2},  # v2: was -0.4 (too timid)
            ],
        },
    )
    if "bal" in _diag:  # v13: hold action_rate at -0.1 (the ramp would undo the rebalance)
        cfg.curriculum.pop("action_rate_weight")
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=duck_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0, "rel_standing_envs": 0.05},
                {"step": 1000 * STEPS, "rel_standing_envs": 0.15},
                {"step": 1500 * STEPS, "rel_standing_envs": 0.2},
            ],
        },
    )

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
        cfg.commands["twist"].ranges.lin_vel_x = RUN_VEL_X if run else LIN_VEL_X
        cfg.commands["twist"].ranges.lin_vel_y = LIN_VEL_Y
        cfg.commands["twist"].ranges.ang_vel_z = ANG_VEL_Z
        cfg.commands["head_pose"].ranges = LOOK_STAGES[-1][1]
    return cfg


def microdog_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        logger="tensorboard",  # pass --agent.logger wandb on the cloud box if you use W&B
        wandb_project="microdog",
        experiment_name="microdog_walk",
        save_interval=100,
        num_steps_per_env=STEPS,
        max_iterations=3000,
    )
