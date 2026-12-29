"""MicroDog RUN task (v2): fast forward trot, after the Microduck running recipe.

Recipe from HannesVonEssen/microduck-running (Vottivott/microduck-playground,
Mjlab-Running-Flat-MicroDuck), which reaches 1.65 m/s in sim on the same
XL330 servo model:

  * forward-only commands (lateral +/-0.02 m/s, yaw +/-0.05 rad/s), long
    episodes with one command each, few standing envs;
  * a FORWARD PROGRESS reward that pays for speed (here capped at command +
    0.3 m/s so slow commands still mean slow), loose speed tracking;
  * weak "stay near the stand pose" and upright terms, so the legs may swing
    wide; no airtime reward (no hop needed);
  * a slow speed curriculum, 0.3-0.5 m/s up to 0.9-1.4 m/s over 3000 iterations.

Same observations and actions as walking (75 / 20), so it warm-starts from the
walking policy. Our v1 run (strict tracking, strong pose term, 1000 iterations,
no progress reward) stalled at 0.42 m/s.
"""

from __future__ import annotations

import math

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from microdog.tasks import mdp as qh_mdp
from mjlab.tasks.velocity import mdp

from mjlab_microduck.tasks import mdp as duck_mdp
from microdog.tasks.walk import STEPS, microdog_ppo_runner_cfg, microdog_walk_env_cfg

LAT, YAW = (-0.02, 0.02), (-0.05, 0.05)
SPEED_STAGES = [  # (iteration, (min, max) forward command m/s)
    (0, (0.30, 0.50)),
    (500, (0.40, 0.65)),
    (1000, (0.50, 0.80)),
    (1500, (0.60, 0.95)),
    (2000, (0.70, 1.10)),
    (2500, (0.80, 1.25)),
    (3000, (0.90, 1.40)),
    (4000, (0.30, 1.10)),  # v15: full range again (run_v14 forgot slow running: 9 falls at 0.4-0.7) capped at the
]                          # speed it reaches (1.05 m/s at a 1.2 command)
PROGRESS_MARGIN = 0.05  # m/s above the command that still earns progress (v14: was 0.3 -> run_v13 overshot every command by ~0.3 m/s)


def forward_progress(env, command_name: str = "twist", margin: float = PROGRESS_MARGIN):
    """Body-forward speed, paid up to (command + margin)."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    return torch.clamp(torch.minimum(vx, cmd + margin), min=0.0)


def microdog_run_env_cfg(play: bool = False):
    cfg = microdog_walk_env_cfg(play=play, run=True, recipe="")
    cfg.episode_length_s = 12.0
    tw = cfg.commands["twist"]
    tw.resampling_time_range = (12.0, 12.0)
    tw.rel_standing_envs = 0.03
    tw.rel_turn_in_place_envs = 0.0
    tw.ranges.lin_vel_x = SPEED_STAGES[-1][1] if play else SPEED_STAGES[0][1]
    tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = LAT, YAW
    cfg.commands["head_pose"].zero_command_prob = 1.0  # head still: run, don't sightsee

    rw = cfg.rewards
    rw["forward_progress"] = RewardTermCfg(func=forward_progress, weight=5.0)
    rw["track_linear_velocity"].weight = 2.0
    rw["track_linear_velocity"].params["std"] = math.sqrt(0.15)
    rw["track_angular_velocity"].weight = 2.0  # v16: 1.0 left a 0.13-0.16 rad/s drift at 0.7-1.0 m/s; v15: was 0.5 / std^2 0.5 -> run_v14 drifted -0.3 rad/s at slow speeds
    rw["track_angular_velocity"].params["std"] = math.sqrt(0.2)
    rw["pose"].weight = 0.15
    rw["upright"].weight = 0.75
    rw["upright"].params["std"] = math.sqrt(0.15)
    rw["body_ang_vel"].weight = -0.01
    rw["angular_momentum"].weight = -0.005
    rw["foot_slip"].weight = -0.05
    rw["air_time"].weight = 0.0
    rw["look_tracking"].weight = 0.3
    rw["action_rate_l2"].weight = -0.02
    rw["joint_speed_limit"] = RewardTermCfg(  # v15: stay under 80% of the XL330 no-load speed (17.8 rad/s)
        func=qh_mdp.joint_speed_over_limit, weight=-0.5,  # v16: -0.05 still let a servo peak at 99.8% of no-load
        params={"limit": 0.8 * 6.5 / 0.366, "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(FL|FR|RL|RR)_.*",))})
    rw["self_collisions"].weight = -3.0  # v14: run_v13 had legs touching 2.3% of the time (limit 1%)
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}

    rw["pair_sync"] = RewardTermCfg(func=qh_mdp.pair_sync, weight=-1.0)
    rw["track_linear_velocity"].params["std"] = math.sqrt(0.05)
    cfg.curriculum.pop("standing_envs", None)
    cfg.curriculum.pop("look_range", None)
    if play:
        cfg.curriculum = {}
    else:
        stages = SPEED_STAGES + [(5400, (0.30, 1.40))]
        cfg.curriculum["command_vel"] = CurriculumTermCfg(
            func=mdp.commands_vel,
            params={
                "command_name": "twist",
                "velocity_stages": [
                    {"step": it * STEPS, "lin_vel_x": v, "lin_vel_y": LAT, "ang_vel_z": YAW} for it, v in stages
                ],
            },
        )
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=duck_mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": -0.02},
                    {"step": 1250 * STEPS, "weight": -0.05},
                    {"step": 2000 * STEPS, "weight": -0.1},
                ],
            },
        )
    return cfg


def microdog_run_runner_cfg():
    rl = microdog_ppo_runner_cfg()
    rl.experiment_name = "microdog_run"
    rl.algorithm.entropy_coef = 0.005  # v14: 0.02 blew the action std up from 0.4 to 1.9 and the policy collapsed (it 1300-2200)
    rl.max_iterations = 4000
    return rl
