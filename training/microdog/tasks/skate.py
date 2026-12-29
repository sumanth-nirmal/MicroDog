"""MicroDog-Skate: the Microduck's roller skates on the FRONT legs, bare rear legs that kick, then lift and glide.

Physics checked first in plain MuJoCo:
  - with the CAD tire hulls the skates did not roll at all (a 0.5 N push didn't move the robot): the hull is a
    ~32-gon resting on a 3 mm facet. build._round_tires swaps them for true cylinders, and drops the XML's 1e-4
    wheel armature (= 0.44 kg of fake mass per wheel) to a realistic 2e-6;
  - after the fix a 0.3 m/s glide on the front skates with the rear feet tucked up keeps ~0.28 m/s for 3 s;
  - a 0.5 N push accelerates it at ~0.4 m/s^2; paddling with the rear feet never leaving the floor moves only
    3-6 cm/s, so the policy must lift the rear feet between kicks (glide reward below).

Task: forward-speed command 0..0.5 m/s (+ small turning), built on the walking env (same BAM servos, DR,
IMU noise, look-around head). Changes:
  - robot: skate model, skate stand as the default pose; wheel joints are not observed (no encoders);
  - feet sensors/rewards use the rear feet only; a tire contact sensor keeps the skates on the floor;
  - rewards follow the Microduck roller-skate recipe (microduck_velocity_rollers_env_cfg): wheel spin is the
    main positive term, glide pays coasting with quiet legs, swings pay only while moving forward, rear-leg
    symmetry, command-over-limit tax, wheel drag added only after skating is learned; plus a skates-down
    penalty and smaller velocity tracking (so 0 = stand still is obeyed).
"""

from __future__ import annotations

import math

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab_microduck.tasks import mdp as duck_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from microdog.robot.constants import (
    FOOT_GEOMS,
    FOOT_SITES,
    NON_WHEEL_JOINTS_EXPR,
    REAR_FOOT_GEOMS,
    REAR_FOOT_SITES,
    TIRE_GEOMS,
    get_microdog_skate_robot_cfg,
)
from microdog.tasks.walk import STEPS, leg_action_scale, microdog_ppo_runner_cfg, microdog_walk_env_cfg

YAW_STD = {r".*hip_yaw": 0.25}  # pose-reward std for the hip-yaw servos (skate steering)
SPEED_X = (0.0, 0.4)  # m/s forward (no reversing). The Microduck skates top out ~0.33 m/s; scripted kick 0.18
TURN = (-0.5, 0.5)  # rad/s
GLIDE_CMD_MIN = 0.05  # glide reward only while asked to move
WHEEL_RADIUS = 0.015  # m (tire cylinder)
REAR_LEG_EXPR = r"^(RL|RR)_(hip_roll|hip_pitch|knee|ankle)$"
# bearing drag (frictionloss, N.m): Microduck lesson, keep the wheels free until skating exists, then add it
WHEEL_FRICTION_STAGES = ((0, (0.0, 0.0)), (800, (0.0, 0.0005)), (1400, (0.0, 0.001)))


def glide(env, sensor_name: str = "feet_ground_contact", command_name: str = "twist", vel_ref: float = 0.15,
          stillness_std: float = 5.0) -> torch.Tensor:
    """Microduck's glide_reward, for a skate: coast with BOTH rear feet up and the rear legs quiet.
    reward = rear_up * forward_gate * stillness * (cmd_x > GLIDE_CMD_MIN)
      forward_gate = clamp(v_fwd / vel_ref, 0, 1): a glide that isn't moving pays nothing;
      stillness = exp(-sum(rear leg joint vel^2) / std^2): a kick in progress pays ~0, a held tuck pays."""
    found = env.scene[sensor_name].data.found
    if found.dim() == 3:
        found = found.squeeze(-1)
    up = (found == 0).all(dim=-1).float()
    gate = duck_mdp._forward_progress_gate(env, vel_ref)
    r = env.scene["robot"]
    ids, _ = r.find_joints(REAR_LEG_EXPR)
    still = torch.exp(-torch.sum(torch.square(r.data.joint_vel[:, ids]), dim=1) / stillness_std**2)
    moving = (env.command_manager.get_command(command_name)[:, 0] > GLIDE_CMD_MIN).float()
    return up * gate * still * moving


def wheel_speed(env, command_name: str = "twist", vel_scale: float = 0.3) -> torch.Tensor:
    """Microduck's wheel_speed_reward (its sole positive task term): pay forward WHEEL spin, so the skates must
    roll (skidding them or walking on them earns nothing). cmd_x * tanh(omega / (vel_scale / r)); it saturates
    near vel_scale, the Microduck's lesson: a target above the reachable speed made it over-drive and tip."""
    r = env.scene["robot"]
    ids, _ = r.find_joints(r".*_passive_wheel_.*")
    omega = r.data.joint_vel[:, ids].mean(dim=1)  # all four spin + for forward (checked in the glide test)
    cmd = env.command_manager.get_command(command_name)[:, 0].clamp(min=0.0)
    return cmd * torch.tanh(omega.clamp(min=0.0) / (vel_scale / WHEEL_RADIUS))


def skates_off_floor(env, sensor_name: str = "tire_contact") -> torch.Tensor:
    """Number of front skates with no tire on the floor (0, 1 or 2)."""
    found = env.scene[sensor_name].data.found
    if found.dim() == 3:
        found = found.squeeze(-1)
    per_skate = (found > 0).float().view(found.shape[0], 2, -1).amax(dim=-1)
    return 2.0 - per_skate.sum(dim=-1)


def _swap(obj, old, new):
    """Point every SceneEntityCfg in a term's params from the 4 feet to the rear feet."""
    for v in (obj.params or {}).values():
        if isinstance(v, SceneEntityCfg):
            for attr, o, n in (("site_names", FOOT_SITES, REAR_FOOT_SITES), ("geom_names", FOOT_GEOMS, REAR_FOOT_GEOMS)):
                if tuple(getattr(v, attr, None) or ()) == o:
                    setattr(v, attr, n)


def microdog_skate_v1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = microdog_walk_env_cfg(play=play)
    # front hip yaws steer the skates; rear ones stay locked (the kick is a straight push)
    cfg.actions["joint_pos"].scale = {**leg_action_scale(lock_yaw=True, front_yaw=True),
                                      **{k: v for k, v in cfg.actions["joint_pos"].scale.items() if "hip_yaw" not in k and "hip_roll" not in k}}
    cfg.scene.entities = {"robot": get_microdog_skate_robot_cfg()}
    cfg.sim.nconmax = 96

    # ---- sensors: rear feet (kick/glide), tires (skates down)
    feet, selfc, scan = cfg.scene.sensors
    feet.primary = ContactMatch(mode="geom", pattern="^(" + "|".join(REAR_FOOT_GEOMS) + ")$", entity="robot")
    scan.frame = tuple(o for o in scan.frame if o.name in REAR_FOOT_SITES)
    tires = ContactSensorCfg(
        name="tire_contact",
        primary=ContactMatch(mode="geom", pattern="^(" + "|".join(TIRE_GEOMS) + ")$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = (feet, selfc, scan, tires)

    # ---- observations: no wheel joints
    for grp in (cfg.observations["actor"].terms, cfg.observations["critic"].terms):
        for name in ("joint_pos", "joint_vel"):
            grp[name].params = {**grp[name].params, "asset_cfg": SceneEntityCfg("robot", joint_names=(NON_WHEEL_JOINTS_EXPR,))}
        for term in grp.values():
            _swap(term, FOOT_SITES, REAR_FOOT_SITES)

    # ---- commands: forward speed + turning, no sideways
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = SPEED_X, (0.0, 0.0), TURN
    tw.rel_standing_envs = 0.1
    tw.rel_turn_in_place_envs = 0.0
    stages = [
        {"step": 0, "lin_vel_x": (0.0, 0.25), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-0.2, 0.2)},
        {"step": 500 * STEPS, "lin_vel_x": (0.0, 0.3), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-0.35, 0.35)},
        {"step": 1000 * STEPS, "lin_vel_x": SPEED_X, "lin_vel_y": (0.0, 0.0), "ang_vel_z": TURN},
    ]
    if "command_vel" in cfg.curriculum:  # (play mode has no curricula)
        cfg.curriculum["command_vel"].params["velocity_stages"] = stages

    # ---- events
    ev = cfg.events
    _swap(ev["foot_friction"], FOOT_GEOMS, REAR_FOOT_GEOMS)
    if "push_robot" in ev:
        ev["push_robot"].params["velocity_range"] = {"x": (-0.2, 0.2), "y": (-0.15, 0.15)}
    ev["wheel_friction"] = EventTermCfg(
        func=dr.joint_friction,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*wheel.*",)), "operation": "abs",
                "ranges": WHEEL_FRICTION_STAGES[0][1]},
    )
    if not play:
        cfg.curriculum["wheel_friction"] = CurriculumTermCfg(
            func=duck_mdp.wheel_friction_curriculum,
            params={"event_name": "wheel_friction",
                    "ranges_stages": [{"step": it * STEPS, "ranges": r} for it, r in WHEEL_FRICTION_STAGES]},
        )

    # ---- rewards
    rw = cfg.rewards
    for term in rw.values():
        _swap(term, FOOT_SITES, REAR_FOOT_SITES)
    # Microduck roller recipe, adapted: wheel spin is the main positive term (the skates must ROLL), velocity
    # tracking kept smaller so the commanded speed (incl. 0 = stand still) is still obeyed
    rw["wheel_speed"] = RewardTermCfg(func=wheel_speed, weight=6.0, params={"vel_scale": 0.3})
    rw["track_linear_velocity"].weight = 2.0
    rw["track_linear_velocity"].params["std"] = math.sqrt(0.02)
    rw["track_angular_velocity"].weight = 1.0
    rw["track_angular_velocity"].params["std"] = math.sqrt(0.1)
    # kick-glide rhythm: pay the coast (glide, quiet legs), pay rear-foot swings only while actually moving
    # (Microduck: ungated air time was farmed by tap-dancing in place), keep both rear legs working
    rw["glide"] = RewardTermCfg(func=glide, weight=3.0)
    rw["air_time"].weight = 0.0
    rw["skating_air_time"] = RewardTermCfg(
        func=duck_mdp.skating_air_time_reward, weight=1.5,
        params={"sensor_name": "feet_ground_contact", "command_name": "twist", "threshold_min": 0.15,
                "threshold_max": 0.45, "vel_gate_ref": 0.15},
    )
    rw["gait_symmetry"] = RewardTermCfg(
        func=duck_mdp.gait_symmetry_penalty, weight=-0.5, params={"sensor_name": "feet_ground_contact"}
    )
    rw["skates_down"] = RewardTermCfg(func=skates_off_floor, weight=-1.0)
    # Microduck: low-kp servos get commanded far past the hard stop to slam it; tax only the command beyond +0.3
    rw["action_over_limit"] = RewardTermCfg(
        func=duck_mdp.action_over_limit_penalty, weight=-0.5, params={"action_name": "joint_pos", "overshoot": 0.3}
    )
    rw["pose"].weight = 0.3
    big = {**YAW_STD, r".*hip_roll": 0.3, r".*hip_pitch": 0.8, r".*knee": 0.8, r".*ankle": 0.6}
    rw["pose"].params["std_walking"] = big
    rw["pose"].params["std_running"] = big
    for name in ("foot_clearance", "foot_swing_height"):
        rw[name].params["target_height"] = 0.03
    rw["look_tracking"].weight = 0.3

    cfg.viewer.distance = 1.0
    # exact coat-touch table (pick_v13 brushed the coat with the front thighs 17% of the time; the thigh has no collision geom)
    from microdog.tasks import mdp as _qh
    cfg.rewards["coat_touch"] = RewardTermCfg(func=_qh.coat_touch, weight=-3.0)
    return cfg


def microdog_skate_runner_cfg():
    rl = microdog_ppo_runner_cfg()
    rl.experiment_name = "microdog_skate"
    rl.max_iterations = 2000
    return rl


# =====================================================================================================================
# Skate v2: the athletic kick-glide. v1 "skated" by wiggling its front skates (a swizzle), rear legs folded and
# idle, head near the floor. v2 starts from the GLIDE pose (constants.skate_glide_pose) and pays the style asked for:
# coast on the front skates with the rear legs up and the front legs still, the rear feet touch the floor only for
# short kicks, the body holds the glide lean with the head up, and speed is judged on a ~1 s average so
# slow-down-then-kick is free. A scripted version of it did 5 kicks at 30 cm/s on average.
# =====================================================================================================================
FRONT_LEG_EXPR = r"^(FL|FR)_(hip_roll|hip_pitch|knee|ankle)$"
GLIDE_PITCH = math.radians(-3.0)  # tandem glide pose holds ~3 deg nose-up (no-yaw tub body: 16 deg nose-down)
SPEED_EMA_S = 1.0
KICK_MAX_S = 0.3  # a rear foot on the floor longer than this is dragging, not kicking
TURN_V2 = (-0.2, 0.2)  # parallel skates turn only by leaning: keep it small


def glide_v2(env, sensor_name: str = "feet_ground_contact", command_name: str = "twist", vel_ref: float = 0.15,
             stillness_std: float = 3.0) -> torch.Tensor:
    """Coast: both rear feet up, moving forward, FRONT legs still (a swizzle or a skate shuffle pays ~0)."""
    found = env.scene[sensor_name].data.found
    if found.dim() == 3:
        found = found.squeeze(-1)
    up = (found == 0).all(dim=-1).float()
    gate = duck_mdp._forward_progress_gate(env, vel_ref)
    r = env.scene["robot"]
    ids, _ = r.find_joints(FRONT_LEG_EXPR)
    still = torch.exp(-torch.sum(torch.square(r.data.joint_vel[:, ids]), dim=1) / stillness_std**2)
    moving = (env.command_manager.get_command(command_name)[:, 0] > GLIDE_CMD_MIN).float()
    return up * gate * still * moving


def rear_drag(env, sensor_name: str = "feet_ground_contact", command_name: str = "twist") -> torch.Tensor:
    """Cost >= 0: rear-foot ground time beyond a kick's KICK_MAX_S (dragging / standing on the rear feet), per foot,
    while asked to move. A kick (short contact) costs nothing."""
    ct = env.scene[sensor_name].data.current_contact_time
    over = (ct - KICK_MAX_S).clamp(min=0.0).clamp(max=1.0)
    moving = (env.command_manager.get_command(command_name)[:, 0] > GLIDE_CMD_MIN).float()
    return over.sum(dim=-1) * moving


def speed_avg_tracking(env, command_name: str = "twist", std: float = math.sqrt(0.01)) -> torch.Tensor:
    """exp(-(EMA_1s(vx) - cmd)^2 / std^2): the AVERAGE speed must match, so a kick's surge and the glide's slow-down
    cancel."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    if not hasattr(env, "_skate_vx_ema") or env._skate_vx_ema.shape[0] != env.num_envs:
        env._skate_vx_ema = vx.clone()
    a = env.step_dt / SPEED_EMA_S
    new = env.episode_length_buf <= 1
    env._skate_vx_ema = torch.where(new, vx, (1 - a) * env._skate_vx_ema + a * vx)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(-torch.square(env._skate_vx_ema - cmd) / std**2)


def glide_lean(env, std: float = 0.15) -> torch.Tensor:
    """Body at the glide lean (GLIDE_PITCH nose-down, level side to side) instead of upright."""
    g = env.scene["robot"].data.projected_gravity_b  # nose-down pitch p: g_x = +sin(p)
    pitch = torch.asin(g[:, 0].clamp(-1, 1))
    return torch.exp(-(torch.square(pitch - GLIDE_PITCH) + torch.square(g[:, 1])) / std**2)


def microdog_skate_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = microdog_skate_v1_env_cfg(play=play)
    cfg.scene.entities = {"robot": get_microdog_skate_robot_cfg(glide=True)}

    tw = cfg.commands["twist"]
    tw.ranges.ang_vel_z = TURN_V2
    if "command_vel" in cfg.curriculum:
        cfg.curriculum["command_vel"].params["velocity_stages"] = [
            {"step": 0, "lin_vel_x": (0.0, 0.25), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-0.05, 0.05)},
            {"step": 500 * STEPS, "lin_vel_x": (0.0, 0.35), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-0.1, 0.1)},
            {"step": 1000 * STEPS, "lin_vel_x": SPEED_X, "lin_vel_y": (0.0, 0.0), "ang_vel_z": TURN_V2},
        ]
    # head = counterweight: look around only a little, often straight ahead
    hp = cfg.commands["head_pose"]
    hp.zero_command_prob = 0.5
    cfg.curriculum.pop("look_range", None)

    rw = cfg.rewards
    for name in ("glide", "skating_air_time", "track_linear_velocity", "upright"):
        rw.pop(name, None)
    rw["air_time"].weight = 0.0
    rw["foot_clearance"].weight = 0.0
    rw["foot_swing_height"].weight = 0.0
    rw["speed_avg"] = RewardTermCfg(func=speed_avg_tracking, weight=3.0)
    rw["glide"] = RewardTermCfg(func=glide_v2, weight=3.0)
    rw["rear_drag"] = RewardTermCfg(func=rear_drag, weight=-2.0)
    rw["glide_lean"] = RewardTermCfg(func=glide_lean, weight=1.5)
    rw["front_still"] = RewardTermCfg(  # no swizzle: front hip_roll / ankle stay at the glide pose
        func=duck_mdp.joint_deviation_l1, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(FL|FR)_(hip_roll|ankle)$",))},
    )
    rw["head_up"] = RewardTermCfg(  # neck / head pitch stay near the glide pose (v1 dropped its head to the floor)
        func=duck_mdp.joint_deviation_l1, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(neck_pitch|head_pitch)$",))},
    )
    rw["look_tracking"].weight = 0.3
    rw["pose"].weight = 0.5
    rw["pose"].params["std_walking"] = {**YAW_STD, r".*hip_roll": 0.2, r".*hip_pitch": 0.8, r".*knee": 0.8, r".*ankle": 0.4}
    rw["pose"].params["std_running"] = rw["pose"].params["std_walking"]
    cfg.viewer.distance = 0.8
    return cfg


# =====================================================================================================================
# Skate v3. v2 review: (1) it kicked with the RIGHT rear leg only (~1.2 kicks/s vs ~0.01 left); (2) its front
# hip/knee rested on the +-90 deg rigid stops 87% of the time, but the real robot has no stop there (software clamps
# the target, the servo holds): v2 stopped moving when the stops were moved away. (3) Turning: MicroDog has no hip
# yaw, so the skates can't steer; scripted tests (one-leg kicks, leaning, ankle twist, foot drag) turn <= 1 deg/s.
# v3: servo-held limits, alternating kicks paid, straight-line commands only (turning needs a design decision).
# Turning was solved later with angled rear kicks, see the end of microdog_skate_env_cfg.
# =====================================================================================================================
SPEED_X_V3 = (0.0, 0.7)
TURN_V3 = (-0.3, 0.3)  # rad/s (~17 deg/s)


def kick_alternation(env, sensor_name: str = "feet_ground_contact", command_name: str = "twist") -> torch.Tensor:
    """Per rear-foot touchdown while moving: both legs kick together +1 (the strongest push: scripted 24 cm/s vs
    10 cm/s alternating), the other leg than last time +0.5, the same leg again -1."""
    found = env.scene[sensor_name].data.found
    if found.dim() == 3:
        found = found.squeeze(-1)
    down = found > 0  # (N, 2): RL, RR
    st = getattr(env, "_kick_state", None)
    if st is None or st[0].shape[0] != env.num_envs:
        st = (down.clone(), torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long))
    prev, last = st
    new = env.episode_length_buf <= 1
    prev = torch.where(new[:, None], down, prev)
    last = torch.where(new, torch.full_like(last, -1), last)
    td = down & ~prev
    both = td.all(dim=1)
    one = td.any(dim=1) & ~both
    leg = td.float().argmax(dim=1)
    r = torch.zeros(env.num_envs, device=env.device)
    r = torch.where(both, torch.ones_like(r), r)
    alt = torch.where(last < 0, torch.zeros_like(r), torch.where(leg != last, 0.5 * torch.ones_like(r), -torch.ones_like(r)))
    r = torch.where(one, alt, r)
    last = torch.where(one, leg, torch.where(both, torch.full_like(last, 2), last))
    env._kick_state = (down.clone(), last)
    moving = (env.command_manager.get_command(command_name)[:, 0] > GLIDE_CMD_MIN).float()
    return r * moving


def microdog_skate_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    from microdog.robot.constants import leg_servo_ranges

    cfg = microdog_skate_v2_env_cfg(play=play)
    cfg.scene.entities = {"robot": get_microdog_skate_robot_cfg(glide=True, servo_stops=True)}
    cfg.actions["joint_pos"].clip = leg_servo_ranges()
    # faster: v2 already averaged 0.5 m/s when asked for 0.4, so ask up to 0.7. Turning only with the
    # hip-yaw servos (they angle the skates: ~13 deg/s at 0.3 rad in a scripted test; without them <= 1 deg/s)
    turn = TURN_V3
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.ang_vel_z = SPEED_X_V3, turn
    if "command_vel" in cfg.curriculum:
        cfg.curriculum["command_vel"].params["velocity_stages"] = [
            {"step": 0, "lin_vel_x": (0.0, 0.4), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)},
            {"step": 400 * STEPS, "lin_vel_x": (0.0, 0.55), "lin_vel_y": (0.0, 0.0),
             "ang_vel_z": (turn[0] / 2, turn[1] / 2)},
            {"step": 900 * STEPS, "lin_vel_x": SPEED_X_V3, "lin_vel_y": (0.0, 0.0), "ang_vel_z": turn},
        ]
    rw = cfg.rewards
    rw["kick_alternation"] = RewardTermCfg(func=kick_alternation, weight=1.5)
    rw["wheel_speed"].params["vel_scale"] = 0.6  # saturated at 0.3 m/s: no reason to go faster
    rw["gait_symmetry"].weight = -1.0
    rw["track_angular_velocity"].weight = 1.5  # steering / heading hold
    return cfg


# Kick pattern by speed: full speed -> both rear legs kick together; medium -> legs alternate;
# slow -> one leg kicks. Touchdowns of the two feet within BOTH_WINDOW_S count as one two-leg kick.
KICK_BOTH_ABOVE = 0.45  # m/s command
KICK_ALT_ABOVE = 0.2
BOTH_WINDOW_S = 0.08


def kick_pattern(env, sensor_name: str = "feet_ground_contact", command_name: str = "twist") -> torch.Tensor:
    """Per rear-foot touchdown, by commanded speed band:
      fast (cmd >= 0.45): first foot 0, the other foot within 0.08 s (= a two-leg kick) +1;
      medium (0.2-0.45): a single-leg kick by the other leg than last time +1, the same leg again -1, two-leg -1;
      slow (0.05-0.2):   a single-leg kick +1, the other foot following within 0.08 s (two-leg) -1."""
    found = env.scene[sensor_name].data.found
    if found.dim() == 3:
        found = found.squeeze(-1)
    down = found > 0  # (N, 2)
    t = env.episode_length_buf.float() * env.step_dt
    st = getattr(env, "_kp_state", None)
    if st is None or st[0].shape[0] != env.num_envs:
        st = (down.clone(), torch.full((env.num_envs, 2), -9.0, device=env.device),
              torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long))
    prev, t_td, last = st
    new = env.episode_length_buf <= 1
    prev = torch.where(new[:, None], down, prev)
    t_td = torch.where(new[:, None], torch.full_like(t_td, -9.0), t_td)
    last = torch.where(new, torch.full_like(last, -1), last)
    td = down & ~prev
    other_recent = (t[:, None] - t_td.flip(1)) < BOTH_WINDOW_S  # the other foot touched down just before
    pair = td & other_recent  # this touchdown completes a two-leg kick
    single = td & ~other_recent
    cmd = env.command_manager.get_command(command_name)[:, 0]
    fast, mid = cmd >= KICK_BOTH_ABOVE, (cmd >= KICK_ALT_ABOVE) & (cmd < KICK_BOTH_ABOVE)
    slow = (cmd > GLIDE_CMD_MIN) & (cmd < KICK_ALT_ABOVE)
    leg = torch.arange(2, device=env.device)[None, :].expand_as(td)
    alt = torch.where(last[:, None] < 0, torch.zeros_like(td, dtype=torch.float),
                      torch.where(leg != last[:, None], 1.0, -1.0))
    r_single = torch.where(mid[:, None], alt, torch.where(slow[:, None], 1.0, 0.0)) * single
    r_pair = torch.where(fast[:, None], 1.0, torch.where(mid[:, None] | slow[:, None], -1.0, 0.0)) * pair
    r = (r_single + r_pair).sum(dim=1)
    t_td = torch.where(td, t[:, None], t_td)
    one = td.sum(dim=1) == 1
    last = torch.where(one, td.float().argmax(dim=1), torch.where(td.all(dim=1), torch.full_like(last, 2), last))
    env._kp_state = (down.clone(), t_td, last)
    return r


def yaw_servo_gain(env, env_ids, scale: float):
    """Startup: multiply the BAM firmware P gain of the hip-yaw servos only (per-joint base kp)."""
    r = env.scene["robot"]
    for ac in r.actuators:
        if not hasattr(ac, "_base_kp"):
            continue
        names = list(ac._target_names) if hasattr(ac, "_target_names") else list(ac.target_names)
        k = torch.full((len(names),), float(ac._base_kp), device=env.device)
        for i, n in enumerate(names):
            if n.endswith("hip_yaw"):
                k[i] *= scale
        ac._base_kp = k


def rear_feet_down_at_stand(env, sensor_name: str = "feet_ground_contact", command_name: str = "twist") -> torch.Tensor:
    """Asked to stand: 1 with both rear feet on the floor, 0.5 with one (v15 stood balancing on its skates)."""
    down = (env.scene[sensor_name].data.found.reshape(env.num_envs, 2, -1) > 0).any(-1).float().mean(1)
    return down * (env.command_manager.get_command(command_name)[:, 0] <= GLIDE_CMD_MIN).float()




def action_over_clip(env, action_name: str = "joint_pos") -> torch.Tensor:
    """Rad by which the network's targets ask past the action clip (the clip hides it in sim; the real
    runtime must apply the same clamps, constants.SKATE_V19_CLAMPS)."""
    t = env.action_manager.get_term(action_name); tgt = t.raw_action * t._scale + t._offset
    return ((tgt - t._clip[..., 1]).clamp(min=0) + (t._clip[..., 0] - tgt).clamp(min=0)).sum(1)


def front_knee_on_stop(env, limit: float = 1.65) -> torch.Tensor:
    """rad by which the front knees sag past the servo range (+-1.57) onto the rigid sim stop (2.07): a real XL330 would stall there."""
    r = env.scene["robot"]; q = r.data.joint_pos[:, [r.joint_names.index("FL_knee"), r.joint_names.index("FR_knee")]]
    return (q.abs() - limit).clamp(min=0.0).sum(1)


def microdog_skate_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = microdog_skate_v3_env_cfg(play=play)
    rw = cfg.rewards
    rw.pop("kick_alternation")
    rw["kick_pattern"] = RewardTermCfg(func=kick_pattern, weight=1.5)
    rw["gait_symmetry"].weight = 0.0  # one-leg kicks are wanted at slow speed
    rw["rear_yaw_lock"] = RewardTermCfg(
        func=duck_mdp.joint_deviation_l1, weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(RL|RR)_hip_yaw$",))},
    )
    # v15 (skate_v14 review + scripted tests):
    # (1) it never kicked: the play cfg had frictionless bearings and training drag arrived late -> drag always
    #     on, realistic U(0.0005, 0.0015) N.m;
    # (2) no steering: at the Microduck firmware P gain (200) the hip-yaw servo is too soft to hold a loaded
    #     skate's angle (0.07-0.14 of 0.3 rad). At P = 800 (a per-servo register on the real XL330) the skates
    #     hold ~0.2-0.25 rad and the glide turns +-0.21 rad/s -> stiffer front yaw servos were tried (scale 1.0 = off),
    #     turn commands +-0.25 rad/s, turning weighted like walking's turn fix;
    # (3) faster: commands up to 1.0 m/s, wheel-speed reward no longer saturates at 0.3 m/s;
    # (4) legs touching 12% -> self-collision cost x3.
    cfg.events["wheel_friction"].params["ranges"] = (0.0005, 0.0015)
    cfg.curriculum.pop("wheel_friction", None)
    cfg.events["yaw_servo_gain"] = EventTermCfg(func=yaw_servo_gain, mode="startup",
                                                params={"scale": 1.0})
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.ang_vel_z = (0.1, 1.0), (-0.25, 0.25)
    if "command_vel" in cfg.curriculum:
        cfg.curriculum.pop("command_vel")
    rw["wheel_speed"].params["vel_scale"] = 1.0
    rw["track_angular_velocity"].weight = 3.0
    rw["track_angular_velocity"].params["std"] = math.sqrt(0.03)
    rw["self_collisions"].weight = -3.0
    # v19 = style A: v15's fast, low skate with quick
    # rear kicks, fine-tuned from skate_v15/model_4498 on top of V15, with its faults fixed. v15 today (realistic tires):
    # 0.22/0.47/0.75/1.0 m/s at 0.2/0.4/0.7/1.0, 0 falls, but self-collision 10.6% (limit 1), coat 0.8-0.9% (limit 0.5),
    # front knees resting on the sim stop 33% at 0.2 m/s. At 1.0 m/s the rear foot hits its own
    # hip at rear knee ~1.16 rad; clamping the rear knee fold at 0.8 rad cut penetrating contact 4.4% -> 1.5%, same speed.
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.ang_vel_z = (0.1, 1.0), (0.0, 0.0)  # straight only; steering is a later stage
    # a resume restores common_step_counter, so the standing_envs curriculum would jump to its last
    # stage (0.2) and overwrite this; v15 already trained at 0.2. Pop it and set 0.2 explicitly.
    cfg.curriculum.pop("standing_envs", None)
    tw.rel_standing_envs = 0.2  # v15 standing: front hips touch each other 65% of the time (sensor); the -10 penalty trains it out
    cl = dict(cfg.actions["joint_pos"].clip)  # rear knees may fold at most 0.8 rad (mirrored: RL +, RR -)
    cl["^RL_knee$"] = (cl["^RL_knee$"][0], 0.8); cl["^RR_knee$"] = (-0.8, cl["^RR_knee$"][1])
    # Counting all contacts as sim2real_check does: v15's 15% self-contact is mostly the
    # left front shin brushing the chest (8.8-13.4%) with the left front hip pitched to its 1.57 rad limit (the right one
    # sits at ~1.08 and never touches). Front hip pitch capped too (mirrored: FL +, FR -).
    fp = 1.3  # rad
    cl["^FL_hip_pitch$"] = (cl["^FL_hip_pitch$"][0], fp); cl["^FR_hip_pitch$"] = (-fp, cl["^FR_hip_pitch$"][1])
    rw["action_over_clip"] = RewardTermCfg(func=action_over_clip, weight=-2.0)  # stay inside the clamps by itself
    # v19 turned head_yaw 1.3-1.8 rad off home even with a zero look command.
    # Holding it at home costs nothing (0 falls, same speed at 0.2-1.0). Clamp it (sim and runtime).
    hy = 0.1  # rad
    cl["^head_yaw$"] = (-hy, hy)
    cfg.actions["joint_pos"].clip = cl
    rw["self_collisions"].weight = -10.0
    rw["coat_touch"].weight = -10.0
    rw["front_knee_stop"] = RewardTermCfg(func=front_knee_on_stop, weight=-20.0)
    cfg.events["tire_resistance"] = EventTermCfg(func=dr.geom_friction, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=TIRE_GEOMS), "operation": "abs",
        "ranges": {0: (0.6, 1.0), 1: (0.001, 0.004), 2: (0.0001125, 0.00045)}, "shared_random": False})
    # v20 = steering by angled kicks, fine-tuned from
    # the final skating policy (v19 model_5997 + head-yaw clip) on top of V15 + V19. Tested by script first: with the rear hip-yaw servos turned 0.1-0.3 rad the rear feet push slightly sideways:
    # v19 untrained turns +36-38 deg/s (RL +0.2, RR +0.3) and -13.7 deg/s (RL +0.3, RR -0.3) at 0.7 m/s, 0 falls, speed kept.
    # Pointing the front skates gives only 2-4 deg/s (servo holds ~0.1 rad under load), so the rear yaw is the steering.
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.ang_vel_z = (0.3, 1.0), (-0.5, 0.5)
    sc = dict(cfg.actions["joint_pos"].scale)  # unlock the rear hip-yaw servos (were scale 0, held at home)
    for k in list(sc):
        if "hip_yaw" in k and ("RL" in k or "RR" in k): sc.pop(k)
    sc[r"^(RL|RR)_hip_yaw$"] = 0.3
    cfg.actions["joint_pos"].scale = sc
    cl = dict(cfg.actions["joint_pos"].clip)
    cl["^RL_hip_yaw$"] = (-0.35, 0.35); cl["^RR_hip_yaw$"] = (-0.35, 0.35)  # tested range +-0.3
    cfg.actions["joint_pos"].clip = cl
    rw.pop("rear_yaw_lock", None)
    # at std sqrt(0.03) a non-turning policy at a 0.5 rad/s command earns exp(-8.3) ~ 0 (no signal), and right
    # turns are only proven to -0.24 rad/s. Wider std so partial turns pay.
    rw["track_angular_velocity"].params["std"] = math.sqrt(0.1)
    return cfg
