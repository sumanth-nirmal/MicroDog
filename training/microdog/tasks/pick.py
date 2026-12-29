"""MicroDog PICK: one 5 s move (PERIOD; 4 s up to v17). Crouch over the sock, bite, stand up holding it.

After Pollen's Microduck ground grasp:

* The head has a REAL mouth (build_spec(open_mouth=True)): the stock model's convex hulls fill the mouth cavity, so
  nothing could ever get between the beak halves.
* The beak is SCRIPTED, not a policy output: closed -> open over phase 0.02-0.10 -> closes over 0.34-0.40 -> stays
  closed (squeezing). On the robot the same table is played with the move, so the timing is part of the deliverable.
* The policy is BLIND to the sock: it sees only a phase clock (cos, sin). The sock is placed at the spot the beak
  reaches (about 9 cm ahead of the front feet) plus noise; the walking / fetch layer lines the dog up first.
* Sticky friction (elliptic cone, impratio 10): with MuJoCo's defaults a pinched object creeps out of the beak's
  wedge although mu >> tan(half wedge) (a soft-friction artefact Pollen measured; our scripted bite test saw it too).

Timeline (fractions of PERIOD, the episode = one cycle + 1 s of holding):
    0.00-0.10  beak opens            0.10-0.24  down over the sock (grasp point tracks a target that descends)
    0.24-0.34  hold low, still       0.34-0.40  beak closes        0.40-0.66  stand up        0.66-1.25  hold

Tested before training: a scripted pose lifted the sock 14 cm in 4 of 7 placements (it missed rotated socks 1 to 1.5 cm
off and a sock 1 cm too close).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.entity import EntityCfg
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

from microdog.robot.build import build_spec, keyframe_poses
from microdog.robot.constants import LEG_JOINTS_EXPR, get_microdog_grasp_robot_cfg
from microdog.robot.poses import solve_pose
from microdog.robot.build import HIP_X
from microdog.robot.sock import LEG_SEGS, SEG, R as SOCK_R, sock_spec
from microdog.tasks.walk import (
    LOOK_JOINTS_EXPR,
    MOUTH_EXPR,
    STEPS,
    microdog_ppo_runner_cfg,
    leg_action_scale,
    microdog_walk_env_cfg,
)

# The policy learns the move itself. Targets = STAND + raw*scale
# (no scripted base), the clean move only as a fading reward hint, the clean-motion rules as strong costs + terminations.
# Trained in three runs, each from the best checkpoint of the one before: 1300 iterations, then stricter feet and contact
# (from 1300), then knees and ankles off their stops (from 1500). The ramps in _v19 start at those iterations.
V19_PLACE_STAGES = ((0, 0.005, 0.15), (400, 0.01, 0.3), (700, 0.015, 0.5))
# scaffold + hint knots (iteration, k). Was (200,1)->(600,0): at it 500 the pure policy held 0/3 and training held fell 0.93->0.58
# after 400, so from model_400 (k 0.5) the fade is slowed to reach 0 at 1000.
V19_FADE = ((200, 1.0), (400, 0.5), (1000, 0.0))
V18C_LIMIT_MARGIN = 0.05  # rad
PERIOD = 5.0  # v18: was 4 s; the 24 % descent gets 0.95 s
EPISODE_S = 6.25
MOUTH_CLOSED, MOUTH_OPEN = -0.087, 0.45          # rad (robotd: -5 deg squeeze, +26 deg open)
OPEN_PHASE, CLOSE_PHASE = (0.02, 0.10), (0.34, 0.40)
ARRIVE_PHASE, LIFT_DONE_PHASE = 0.24, 0.66
LIFTED_Z = 0.025                                  # sock segment height (centre) that counts as off the floor
PRIV_CLAMP = 0.5  # m (and rad for the beak, which opens less): critic sock obs, see privileged()
HOLD_DIST = 0.02                                  # segment within this of the pads' midpoint = in the beak
# The scripted-test pose (beak 68 deg nose-down, lips ~1 cm up, CoM 1.9 cm inside the feet): it fixes the nominal
# sock spot and the beak-pitch preference. (height, body pitch deg, neck_pitch, head_pitch, foot_dx, foot_dx_rear)
# v18 pose, found by a search: feet stay where STAND has them, every joint >= 0.36 rad from its limit, CoM 2 cm
# inside the soles, no body contact. Up to v17 the front knees / ankles sat ON their limits.
GRASP_H, GRASP_PITCH, GRASP_DX, GRASP_NECK, GRASP_HEAD = 0.085, math.radians(31.0), -0.045, -1.159, -0.478
BEAK_PITCH_DEG = 62.0  # the tuned clean move holds ~62 deg (70 fought ref_head)
# (iteration, placement noise m, sock yaw noise rad): blind grasp -> robustness comes from the placement DR
# v18: the last stage started at 900 > max_iterations 800, so it was never trained (but eval/video used it)
PLACE_STAGES = ((0, 0.005, 0.15), (250, 0.01, 0.3), (500, 0.015, 0.5))


def motion_pose(model: mujoco.MjModel, u: float) -> np.ndarray:
    """The clean move: u = 0 STAND, u = 1 grasp. Every in-between pose is solved with all four feet planted and flat."""
    st = keyframe_poses(model, True)["STAND"]
    pit, dx = u * GRASP_PITCH, u * GRASP_DX
    base = 2 * HIP_X  # STAND: every foot right under its hip
    hd = {n: float(st[model.jnt_qposadr[model.joint(n).id]]) for n in ("neck_pitch", "head_pitch")}
    return solve_pose(model, float(st[2]) + u * (GRASP_H - float(st[2])), ankle=True, pitch=pit, foot_dx=dx,
                      foot_dx_rear=dx - (base - 2 * HIP_X * math.cos(pit)),
                      head={"neck_pitch": hd["neck_pitch"] + u * (GRASP_NECK - hd["neck_pitch"]),
                            "head_pitch": hd["head_pitch"] + u * (GRASP_HEAD - hd["head_pitch"]),
                            "head_yaw": 0.0, "head_roll": 0.0, "mouth": 0.0})


def grasp_pose_q(model: mujoco.MjModel) -> np.ndarray:
    q = motion_pose(model, 1.0)
    q[model.jnt_qposadr[model.joint("mouth").id]] = MOUTH_OPEN
    return q


KNOTS = 21


def motion_u(phi: torch.Tensor) -> torch.Tensor:
    """Phase -> how far down (0..1), eased: down 0.05-0.24, hold through the bite, up 0.42-0.66."""
    e = lambda x: 0.5 - 0.5 * torch.cos(math.pi * torch.clamp(x, 0, 1))
    up0 = CLOSE_PHASE[1] + 0.02
    return e((phi - 0.05) / (ARRIVE_PHASE - 0.05)) * (1 - e((phi - up0) / (LIFT_DONE_PHASE - up0)))


_TABLE: dict[str, torch.Tensor] = {}


def ref_joint_pos(env, names: list[str]) -> torch.Tensor:
    """(N, len(names)) joint angles of the clean move at the current phase."""
    key = ",".join(names) + str(env.device)
    if key not in _TABLE:
        m = build_spec(True, open_mouth=True).compile()
        Q = [motion_pose(m, k / (KNOTS - 1)) for k in range(KNOTS)]
        adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
        _TABLE[key] = torch.tensor(np.array(Q)[:, adr], device=env.device, dtype=torch.float32)
    T = _TABLE[key]
    x = motion_u(_p(env).phase()) * (KNOTS - 1)
    i = x.floor().long().clamp(0, KNOTS - 2)
    return T[i] + (x - i)[:, None] * (T[i + 1] - T[i])


FF_PATH = Path(__file__).resolve().parents[1] / "robot" / "pick_ff.npz"  # servo sag, tuned once in simulation


def sag_offset(env, names: list[str]) -> torch.Tensor:
    """Extra target (rad) per phase that cancels the servos' sag under load, so the joints really reach the clean move.
    Without it the front heels lifted 5 mm and the beak stopped 2.7 cm short."""
    key = "ff" + ",".join(names) + str(env.device)
    if key not in _TABLE:
        if FF_PATH.exists():
            z = np.load(FF_PATH)
            col = [list(z["names"]).index(n) for n in names]
            _TABLE[key] = torch.tensor(z["ff"][:, col], device=env.device, dtype=torch.float32)
        else:
            _TABLE[key] = torch.zeros(101, len(names), device=env.device)
    T = _TABLE[key]
    x = _p(env).phase().clamp(0, 1) * (len(T) - 1)
    i = x.floor().long().clamp(0, len(T) - 2)
    return T[i] + (x - i)[:, None] * (T[i + 1] - T[i])


class RefPositionAction(JointPositionAction):
    """v18: target = clean move at this phase + small policy correction. v13-v17 learned the whole body motion from
    scratch and found a twisted, tiptoe one. On the robot: the same table, played like the beak's."""

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        if not hasattr(self, "_stand"):
            m = build_spec(True, open_mouth=True).compile(); q = keyframe_poses(m, True)["STAND"]
            self._stand = torch.tensor([q[m.jnt_qposadr[m.joint(n).id]] for n in self._target_names], device=self._raw_actions.device, dtype=torch.float32)
            lim = self._entity.data.joint_pos_limits[0, self._target_ids]
            self._lo, self._hi = lim[:, 0] + V18C_LIMIT_MARGIN, lim[:, 1] - V18C_LIMIT_MARGIN
            sl = self._entity.data.soft_joint_pos_limits[0, self._target_ids]
            self._lo, self._hi = torch.maximum(self._lo, sl[:, 0] + 0.06), torch.minimum(self._hi, sl[:, 1] - 0.06)
        k = _p(self._env).scaffold_k  # the clean move as a fading scaffold on the action (0 in play/eval)
        base = self._stand
        if k > 0:
            n = list(self._target_names)
            base = self._stand + k * (ref_joint_pos(self._env, n) + sag_offset(self._env, n) - self._stand)
        self._processed_actions = torch.maximum(torch.minimum(self._raw_actions * self._scale + base, self._hi), self._lo)


class RefPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return RefPositionAction(self, env)


def nominal_spot() -> float:
    """Forward distance (m) from the standing torso to where the pads come down: front feet stay planted."""
    m = build_spec(True, open_mouth=True).compile()
    d = mujoco.MjData(m)
    d.qpos[:] = keyframe_poses(m, True)["STAND"]
    mujoco.mj_kinematics(m, d)
    feet_stand = np.mean([d.site(f"{l}_foot").xpos[0] for l in ("FL", "FR")]) - d.qpos[0]
    d.qpos[:] = grasp_pose_q(m)
    mujoco.mj_kinematics(m, d)
    feet = np.mean([d.site(f"{l}_foot").xpos[0] for l in ("FL", "FR")])
    pad = 0.5 * (d.site("head_pad_up").xpos[0] + d.site("head_pad_low").xpos[0])
    return float(feet_stand + pad - feet)


def phase_mouth(phi: torch.Tensor, open_rad: torch.Tensor, close_at: torch.Tensor) -> torch.Tensor:
    o = torch.clamp((phi - OPEN_PHASE[0]) / (OPEN_PHASE[1] - OPEN_PHASE[0]), 0, 1)
    c = torch.clamp((phi - close_at) / (CLOSE_PHASE[1] - CLOSE_PHASE[0]), 0, 1)
    u = o * (1 - c)
    return MOUTH_CLOSED + u * (open_rad - MOUTH_CLOSED)


# ---------------------------------------------------------------- command
class PickCommand(CommandTerm):
    """Phase clock (the policy's only task input), the scripted beak, and the sock placement."""

    cfg: "PickCommandCfg"

    def __init__(self, cfg: "PickCommandCfg", env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.sock = env.scene["bone"]
        n, dev = self.num_envs, self.device
        self.pending = torch.ones(n, dtype=torch.bool, device=dev)
        self.spawn = torch.zeros(n, 3, device=dev)
        self.pad_start_z = torch.full((n,), 0.12, device=dev)
        self.heading0 = torch.zeros(n, device=dev)
        self.feet0 = torch.zeros(n, 4, 2, device=dev)
        self.foot_ids = [self.robot.find_sites(f"{l}_foot")[0][0] for l in ("FL", "FR", "RL", "RR")]
        self.open_rad = torch.full((n,), MOUTH_OPEN, device=dev)
        self.close_at = torch.full((n,), CLOSE_PHASE[0], device=dev)
        self.obs = torch.zeros(n, 3, device=dev)  # cos, sin, monotonic clock
        self.nominal_x = nominal_spot()
        self.noise, self.yaw_noise = PLACE_STAGES[cfg.start_stage][1:]
        self.scaffold_k = 0.0  # v19: set by the scaffold curriculum during training only
        self.mouth_id = self.robot.find_joints(MOUTH_EXPR)[0][0]
        self.pad_ids = [self.robot.find_sites(s)[0][0] for s in ("head_pad_up", "head_pad_low")]
        self.lip_ids = [self.robot.find_sites(s)[0][0] for s in ("head_lip_up", "head_jaw_tip_bottom")]
        for k in ("held", "lift_cm", "pad_height_cm", "sock_pushed_cm"):
            self.metrics[k] = torch.zeros(n, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self.obs

    # state -------------------------------------------------------------
    def phase(self) -> torch.Tensor:
        return torch.clamp(self._env.episode_length_buf * self._env.step_dt / PERIOD, 0.0, 1.25)

    def pads(self) -> torch.Tensor:
        p = self.robot.data.site_pos_w
        return 0.5 * (p[:, self.pad_ids[0]] + p[:, self.pad_ids[1]])

    def points(self) -> torch.Tensor:
        return self.sock.data.body_link_pos_w  # (B, SEGS, 3)

    def grab_point(self) -> torch.Tensor:
        return self.points()[:, :LEG_SEGS].mean(1)

    def in_beak(self) -> torch.Tensor:
        """Distance of the closest sock segment to the pads' midpoint, and that segment's height."""
        p = self.points()
        d = torch.norm(p - self.pads()[:, None], dim=2)
        i = d.argmin(1)
        return d.min(1).values, p[torch.arange(p.shape[0], device=p.device), i, 2]

    def held(self) -> torch.Tensor:
        d, z = self.in_beak()
        floor_free = self.points()[:, :, 2].min(1).values > SOCK_R + 0.004
        return (d < HOLD_DIST) & (z > LIFTED_Z) & floor_free

    def lip_heights(self) -> torch.Tensor:
        return self.robot.data.site_pos_w[:, self.lip_ids, 2]

    # CommandTerm API ---------------------------------------------------
    def _update_metrics(self) -> None:
        d, z = self.in_beak()
        self.metrics["held"] = self.held().float()
        self.metrics["lift_cm"] = 100 * (z - SOCK_R) * (d < HOLD_DIST)
        self.metrics["pad_height_cm"] = 100 * self.pads()[:, 2]
        self.metrics["sock_pushed_cm"] = 100 * torch.norm(self.grab_point()[:, :2] - self.spawn[:, :2], dim=1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.pending[env_ids] = True  # placed on the next update, from the robot's post-reset pose (fetch v1 bug)
        n = len(env_ids)
        self.open_rad[env_ids] = MOUTH_OPEN * torch.empty(n, device=self.device).uniform_(0.9, 1.05)
        self.close_at[env_ids] = CLOSE_PHASE[0] + torch.empty(n, device=self.device).uniform_(-0.01, 0.01)

    def _place(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        root = self.robot.data.root_link_pos_w[env_ids]
        heading = self.robot.data.heading_w[env_ids]
        nx = self.nominal_x[env_ids] if torch.is_tensor(self.nominal_x) else self.nominal_x  # per-env (grasp search)
        dx = nx + torch.empty(n, device=self.device).uniform_(-self.noise, self.noise)
        dy = torch.empty(n, device=self.device).uniform_(-self.noise, self.noise)
        c, s = torch.cos(heading), torch.sin(heading)
        centre = root.clone()
        centre[:, 0] += c * dx - s * dy
        centre[:, 1] += s * dx + c * dy
        # the sock lies ACROSS the beak (Pollen: a blind move cannot fit a long object lengthwise)
        yaw = heading + math.pi / 2 + torch.empty(n, device=self.device).uniform_(-self.yaw_noise, self.yaw_noise)
        half_len = (LEG_SEGS - 1) * SEG / 2  # cuff (segment 0) -> middle of the leg tube = the grab point
        pos = centre.clone()
        pos[:, 0] -= half_len * torch.cos(yaw)
        pos[:, 1] -= half_len * torch.sin(yaw)
        pos[:, 2] = SOCK_R + 0.0005
        z = torch.zeros(n, device=self.device)
        self.sock.write_root_link_pose_to_sim(torch.cat([pos, quat_from_euler_xyz(z, z, yaw)], -1), env_ids=env_ids)
        self.sock.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=env_ids)
        self.spawn[env_ids] = centre
        self.spawn[env_ids, 2] = SOCK_R
        self.pad_start_z[env_ids] = self.pads()[env_ids, 2]
        self.heading0[env_ids] = heading
        self.feet0[env_ids] = self.robot.data.site_pos_w[env_ids][:, self.foot_ids, :2]
        self.pending[env_ids] = False

    def _update_command(self) -> None:
        ids = self.pending.nonzero(as_tuple=False).flatten()
        if len(ids):
            self._place(ids)
        phi = self.phase()
        self.obs[:, 0] = torch.cos(2 * math.pi * torch.clamp(phi, max=1.0))
        self.obs[:, 1] = torch.sin(2 * math.pi * torch.clamp(phi, max=1.0))
        self.obs[:, 2] = phi / 1.25  # after phase 1 cos/sin repeat phase 0: the hold looked like the start to the critic
        # the scripted beak: the policy never drives the mouth
        tgt = phase_mouth(phi, self.open_rad, self.close_at)
        self.robot.data.joint_pos_target[:, self.mouth_id] = tgt

    def privileged(self) -> torch.Tensor:
        q, p = self.robot.data.root_link_quat_w, self.robot.data.root_link_pos_w
        d, z = self.in_beak()
        out = torch.cat([quat_apply_inverse(q, self.spawn - p), quat_apply_inverse(q, self.grab_point() - p),
                         self.robot.data.joint_pos[:, self.mouth_id:self.mouth_id + 1], d[:, None], z[:, None]], -1)
        # v17: a contact glitch can fling one sock tens of metres. Unclamped, that one value blew the critic's running
        # obs std from 0.9 to 22-27 (pick_v15, it 1600-1700): the critic went blind to the sock and PPO forgot the grab.
        return torch.nan_to_num(out, nan=0.0, posinf=PRIV_CLAMP, neginf=-PRIV_CLAMP).clamp(-PRIV_CLAMP, PRIV_CLAMP)


@dataclass(kw_only=True)
class PickCommandCfg(CommandTermCfg):
    start_stage: int = 0

    def build(self, env) -> PickCommand:
        return PickCommand(self, env)


def _p(env) -> PickCommand:
    return env.command_manager.get_term("pick")


def pick_privileged(env):
    return _p(env).privileged()


# ---------------------------------------------------------------- rewards
def approach_track(env, std: float):
    """phase 0.05-0.40: pads' midpoint -> a target above the sock that descends linearly to it by ARRIVE_PHASE.
    The target's xy never leaves the sock, so a vertical final approach is the argmax; being early pays nothing."""
    f = _p(env)
    phi = f.phase()
    u = torch.clamp((phi - 0.05) / (ARRIVE_PHASE - 0.05), 0, 1)
    tgt = f.spawn.clone()
    tgt[:, 2] = f.pad_start_z + u * (SOCK_R + 0.004 - f.pad_start_z)
    d = torch.norm(f.pads() - tgt, dim=1)
    return torch.exp(-torch.square(d / std)) * ((phi >= 0.05) & (phi < CLOSE_PHASE[1] + 0.02))


def grasp_held(env):
    f = _p(env)
    return f.held().float() * (f.phase() >= CLOSE_PHASE[1])


def grasp_lift(env):
    """After the bite: height of the sock segment in the beak, up to 6 cm."""
    f = _p(env)
    d, z = f.in_beak()
    return torch.clamp((z - SOCK_R) / 0.06, 0, 1) * (d < HOLD_DIST) * (f.phase() >= CLOSE_PHASE[1])


def sock_pushed(env, cap: float = 0.05):
    """Before the bite closes: how far the sock was shoved (a sideways / frontal approach pushes it away)."""
    f = _p(env)
    d = torch.norm(f.grab_point()[:, :2] - f.spawn[:, :2], dim=1)
    return torch.clamp(d, max=cap) * (f.phase() < CLOSE_PHASE[1])


def beak_in_floor(env, margin: float = 0.001):
    """Lips below the floor (m): the beak must hover, not dig (the sim lets it, the real floor does not)."""
    return torch.clamp(margin - _p(env).lip_heights(), min=0).sum(1)


def _head_pitch_deg(env) -> torch.Tensor:
    """Beak pitch, nose-down positive: the head's forward axis is its local -z, so sin(pitch) = R[2, 2]."""
    r = _p(env).robot
    hid = r.find_bodies("head_bottom_head_shell")[0][0]
    w, x, y, z = r.data.body_link_quat_w[:, hid].unbind(-1)
    return torch.rad2deg(torch.asin(torch.clamp(1 - 2 * (x * x + y * y), -1, 1)))


def beak_pitch_pref(env, std_deg: float):
    f = _p(env)
    phi = f.phase()
    err = _head_pitch_deg(env) - BEAK_PITCH_DEG
    return torch.exp(-torch.square(err / std_deg)) * ((phi >= 0.20) & (phi < CLOSE_PHASE[1]))


_STAND: dict[str, torch.Tensor] = {}


def return_stand(env, std: float, asset_cfg: SceneEntityCfg):
    """After LIFT_DONE_PHASE: legs back to STAND."""
    asset = env.scene[asset_cfg.name]
    key = str(asset_cfg.joint_ids)  # v15: one cache entry per joint group (legs, head)
    if key not in _STAND:
        m = build_spec(True, open_mouth=True).compile()
        q = keyframe_poses(m, True)["STAND"]
        _STAND[key] = torch.tensor([q[m.jnt_qposadr[m.joint(asset.joint_names[j]).id]] for j in asset_cfg.joint_ids],
                                   device=env.device, dtype=torch.float32)
    err = torch.mean(torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - _STAND[key]), dim=1)
    return torch.exp(-err / std**2) * (_p(env).phase() >= LIFT_DONE_PHASE)


def head_carry_held(env, asset_cfg: SceneEntityCfg):
    """v16: head back to STAND after the lift, paid ONLY while the sock is in the beak. v15 paid it without the sock
    (the policy stopped grabbing at it 1720) and its narrow Gaussian was flat at the real error (head twisted 1.2-1.7 rad
    in yaw, neck 1.3 rad down). Pay ramps in over 1.5 s (no reward for whipping the head up), linear part reaches far.
    A scripted 1.5 s head-up after the policy's lift kept the sock 54 of 55 times."""
    asset, f = env.scene[asset_cfg.name], _p(env)
    return_stand(env, 1.0, asset_cfg)  # fills the STAND cache for these joints
    err = asset.data.joint_pos[:, asset_cfg.joint_ids] - _STAND[str(asset_cfg.joint_ids)]
    pose = 0.5 * torch.exp(-err.square().mean(1) / 0.3**2) + 0.5 * torch.clamp(1.0 - err.abs().mean(1) / 1.5, min=0.0)
    ramp = torch.clamp((f.phase() - LIFT_DONE_PHASE) * PERIOD / 1.5, 0.0, 1.0)
    return f.held().float() * ramp * pose


def body_pitch_excess(env, max_deg: float):
    """v15: squared torso tilt past max_deg (rad^2). pick_v13 tipped nose-down far past the 30 deg grasp design."""
    g = env.scene["robot"].data.projected_gravity_b
    tilt = torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0))
    return torch.square(torch.clamp(tilt - math.radians(max_deg), min=0.0))


def carry_level(env):
    """v15: after the lift, torso level (gravity straight down in the body frame)."""
    g = env.scene["robot"].data.projected_gravity_b
    return torch.exp(-torch.sum(torch.square(g[:, :2]), dim=1) / 0.02) * (_p(env).phase() >= LIFT_DONE_PHASE)


def ref_track(env, std: float, asset_cfg: SceneEntityCfg):
    """v18: joints follow the clean move (all phases)."""
    a = env.scene[asset_cfg.name]
    err = a.data.joint_pos[:, asset_cfg.joint_ids] - ref_joint_pos(env, [a.joint_names[j] for j in asset_cfg.joint_ids])
    return torch.exp(-err.square().mean(1) / std**2)


def body_attitude(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(pitch nose-down, roll, yaw drift since the start), rad."""
    f = _p(env)
    g = f.robot.data.projected_gravity_b
    d = f.robot.data.heading_w - f.heading0
    return torch.asin(g[:, 0].clamp(-1, 1)), torch.asin(g[:, 1].clamp(-1, 1)), torch.atan2(torch.sin(d), torch.cos(d))


def v19_body_cost(env, pitch_max_deg: float = 35.0):
    """v19: roll^2 + yaw drift^2 + pitch past pitch_max (rad^2). The bow depth is the policy's choice, a nose-dive is not."""
    p, r, y = body_attitude(env)
    return r.square() + y.square() + torch.clamp(p.abs() - math.radians(pitch_max_deg), min=0).square()


def v19_k(it: float, fade=None) -> float:
    fade = fade or V19_FADE
    if it <= fade[0][0]: return fade[0][1]
    for (a, ka), (b, kb) in zip(fade, fade[1:]):
        if it <= b: return ka + (kb - ka) * (it - a) / (b - a)
    return fade[-1][1]


def v19_scaffold(env, env_ids, fade):
    it = env.common_step_counter // STEPS
    k = float(v19_k(it, fade))
    _p(env).scaffold_k = k
    return torch.tensor(k)


def v19_foot_tilt(env, dead_deg: float = 6.0):
    """Tilt past a deadband (servo sag at STAND is ~4.7 deg/foot), squared + linear (rad)."""
    x = torch.clamp(foot_tilt(env) - math.radians(dead_deg), min=0)
    return (x.square() + 0.25 * x).sum(1)


def v19_feet_moved(env, dead: float = 0.003):
    f = _p(env)
    return torch.clamp(torch.norm(f.robot.data.site_pos_w[:, f.foot_ids, :2] - f.feet0, dim=2) - dead, min=0).sum(1)


V19C_BODY_FLOOR_PATTERN = r"^(?!.*(foot|upper_beak|jaw_plate)).*_collision$"
_MIRROR: dict = {}


def leg_mirror(env, dead: float = 0.10):
    """v19c: front and rear legs mirror each other (FR knee folded to its stop 77%, foot into own hip). Signs: L = -R."""
    r = env.scene["robot"]; key = str(env.device)
    if key not in _MIRROR:
        n = list(r.joint_names); L, R = [], []
        for l, rr in (("FL", "FR"), ("RL", "RR")):
            for j in ("hip_pitch", "knee", "ankle"):
                L.append(n.index(f"{l}_{j}")); R.append(n.index(f"{rr}_{j}"))
        _MIRROR[key] = (torch.tensor(L, device=env.device), torch.tensor(R, device=env.device))
    L, R = _MIRROR[key]; q = r.data.joint_pos
    return torch.clamp((q[:, L] + q[:, R]).abs() - dead, min=0).square().sum(1)


_FOLD: dict = {}


def leg_folded(env, free_hold: float = 1.25, free_move: float = 1.33):
    """v19d: knees and ankles folded too far (measured angle, so gravity sag counts). A plain stand sags to 1.10-1.20; the at-limit
    band starts at 1.38. v19c held the sock with FR/RR knee at 1.41-1.46. Looser during the move so the approved bow stays."""
    r = env.scene["robot"]; key = str(env.device)
    if key not in _FOLD:
        n = list(r.joint_names)
        _FOLD[key] = torch.tensor([n.index(f"{l}_{j}") for l in ("FL", "FR", "RL", "RR") for j in ("knee", "ankle")], device=env.device)
    ph = _p(env).phase()
    free = torch.where((ph >= LIFT_DONE_PHASE) | (ph < 0.05), free_hold, free_move)[:, None]
    e = torch.clamp(r.data.joint_pos[:, _FOLD[key]].abs() - free, min=0)
    return (e.square() + 0.25 * e).sum(1)


_HEAD_HOLD: dict = {}


def head_hold(env, dead: float = 0.10):
    """v19d: neck/head pitch back to STAND while carrying (v19c 1598 carried the head 0.31-0.34 rad low)."""
    r = env.scene["robot"]; key = str(env.device)
    if key not in _HEAD_HOLD:
        m = build_spec(True, open_mouth=True).compile(); q = keyframe_poses(m, True)["STAND"]; ns = ("neck_pitch", "head_pitch")
        _HEAD_HOLD[key] = (torch.tensor([list(r.joint_names).index(n) for n in ns], device=env.device),
                           torch.tensor([float(q[m.jnt_qposadr[m.joint(n).id]]) for n in ns], device=env.device, dtype=torch.float32))
    ids, st = _HEAD_HOLD[key]
    e = torch.clamp((r.data.joint_pos[:, ids] - st).abs() - dead, min=0)
    return e.square().sum(1) * (_p(env).phase() >= LIFT_DONE_PHASE)


def body_floor(env):
    return (env.scene["body_floor"].data.found > 0).float().sum(1)


def head_side(env, dead: float = 0.05):
    r = env.scene["robot"]; ids = [r.joint_names.index(n) for n in ("head_yaw", "head_roll")]
    return torch.clamp(r.data.joint_pos[:, ids].abs() - dead, min=0).square().sum(1)


def v19_bad_pose(env, roll_deg: float = 20.0, pitch_deg: float = 50.0, yaw_deg: float = 25.0, tilt_deg: float = 30.0):
    """v19 termination (hard rule): twisted, nose-dived, turned away, or a sole tipped up (tiptoe)."""
    p, r, y = body_attitude(env)
    return ((r.abs() > math.radians(roll_deg)) | (p.abs() > math.radians(pitch_deg)) | (y.abs() > math.radians(yaw_deg))
            | (foot_tilt(env).amax(1) > math.radians(tilt_deg)))


def body_twist(env):
    """v18 cost: roll^2 + yaw drift^2 + (pitch - clean move's pitch)^2, rad^2. v17 twisted ~40 deg sideways, unpunished."""
    p, r, y = body_attitude(env)
    return r.square() + y.square() + (p - motion_u(_p(env).phase()) * GRASP_PITCH).square()


_SOLE_UP: dict[str, torch.Tensor] = {}


def foot_tilt(env) -> torch.Tensor:
    """(N, 4) angle of each sole from flat, rad."""
    f = _p(env)
    key = str(env.device)
    if key not in _SOLE_UP:
        m = build_spec(True, open_mouth=True).compile()
        d = mujoco.MjData(m)
        d.qpos[:] = keyframe_poses(m, True)["STAND"]
        mujoco.mj_kinematics(m, d)
        _SOLE_UP[key] = torch.tensor(np.array([d.site(f"{l}_foot").xmat.reshape(3, 3)[2] for l in ("FL", "FR", "RL", "RR")]),
                                     device=env.device, dtype=torch.float32)
    q = f.robot.data.site_quat_w[:, f.foot_ids]
    w, x, y, z = q.unbind(-1)
    row = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)  # world z in site frame
    return torch.acos((row * _SOLE_UP[key]).sum(-1).clamp(-1, 1))


def foot_tilt_cost(env):
    return foot_tilt(env).square().sum(1)


def feet_lifted(env, sensor_name: str):
    """v18 cost: number of feet off the floor. (feet_down paid 0.5 in total: v17 had a foot up ~30 % of the time.)"""
    return (env.scene[sensor_name].data.found <= 0).float().sum(1)


def feet_moved(env):
    """v18 cost: how far the feet slid from where they stood (m, summed). The stock foot_slip term is gated on a walking
    command, which is 0 here, so it was never active."""
    f = _p(env)
    return torch.norm(f.robot.data.site_pos_w[:, f.foot_ids, :2] - f.feet0, dim=2).sum(1)


def feet_down(env, sensor_name: str):
    return (env.scene[sensor_name].data.found > 0).float().mean(1)


def target_overrun(env):
    """Commanded targets past the joint range (rad, summed): the real servo would brace on its stop (Pollen R7/R8)."""
    term = env.action_manager.get_term("joint_pos")
    r = env.scene["robot"]
    ids = term._target_ids
    tgt = term._processed_actions
    lim = r.data.joint_pos_limits[:, ids]
    return (torch.clamp(lim[..., 0] - tgt, min=0) + torch.clamp(tgt - lim[..., 1], min=0)).sum(1)


def place_curriculum(env, env_ids, stages):
    f = _p(env)
    it = env.common_step_counter // STEPS
    for start, noise, yaw in stages:
        if it >= start:
            f.noise, f.yaw_noise = noise, yaw
    return torch.tensor(f.noise)


# ---------------------------------------------------------------- env
def microdog_pick_env_cfg(play: bool = False):
    cfg = microdog_walk_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_S
    cfg.scene.entities["robot"] = get_microdog_grasp_robot_cfg()
    cfg.scene.entities["bone"] = EntityCfg(spec_fn=sock_spec)
    cfg.sim.nconmax = 96
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = 10.0

    # actions: legs + the 4 head joints (the beak is scripted by the command)
    act = cfg.actions["joint_pos"]
    assert isinstance(act, JointPositionActionCfg)
    leg_sc = {k: (0.25 if v else 0.0) for k, v in leg_action_scale(lock_yaw=True).items()}
    kw = {k: getattr(act, k) for k in act.__dataclass_fields__ if k not in ("actuator_names", "scale")}
    cfg.actions["joint_pos"] = RefPositionActionCfg(
        **kw, actuator_names=(LEG_JOINTS_EXPR, LOOK_JOINTS_EXPR),
        scale=leg_sc | {r"^(neck_pitch|head_pitch)$": 0.3, r"^(head_yaw|head_roll)$": 0.15})
    cfg.events.pop("hold_mouth", None)

    # walk + look commands stay in the obs (same layout as walking), held at 0
    tw = cfg.commands["twist"]
    tw.rel_standing_envs, tw.rel_turn_in_place_envs = 1.0, 0.0
    tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands["head_pose"].zero_command_prob = 1.0
    cfg.commands["pick"] = PickCommandCfg(resampling_time_range=(1e9, 1e9),
                                          start_stage=len(PLACE_STAGES) - 1 if play else 0)
    for grp in ("actor", "critic"):
        cfg.observations[grp].terms["pick_phase"] = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "pick"})
    cfg.observations["critic"].terms["pick_privileged"] = ObservationTermCfg(func=pick_privileged)

    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}

    rw = cfg.rewards
    for k in ("track_linear_velocity", "track_angular_velocity", "pose", "air_time", "foot_clearance",
              "foot_swing_height", "look_tracking", "soft_landing", "upright"):
        rw.pop(k, None)
    legs = SceneEntityCfg("robot", joint_names=(LEG_JOINTS_EXPR,))
    rw["approach"] = RewardTermCfg(func=approach_track, weight=4.0, params={"std": 0.03})
    rw["held"] = RewardTermCfg(func=grasp_held, weight=6.0)
    rw["lift"] = RewardTermCfg(func=grasp_lift, weight=4.0)
    rw["sock_pushed"] = RewardTermCfg(func=sock_pushed, weight=-40.0)
    rw["beak_in_floor"] = RewardTermCfg(func=beak_in_floor, weight=-300.0)
    rw["beak_pitch"] = RewardTermCfg(func=beak_pitch_pref, weight=1.0, params={"std_deg": 12.0})
    head = SceneEntityCfg("robot", joint_names=(LOOK_JOINTS_EXPR,))
    rw["ref_legs"] = RewardTermCfg(func=ref_track, weight=3.0, params={"std": 0.15, "asset_cfg": legs})
    rw["ref_head"] = RewardTermCfg(func=ref_track, weight=2.0, params={"std": 0.2, "asset_cfg": head})
    rw["body_twist"] = RewardTermCfg(func=body_twist, weight=-20.0)
    rw["foot_tilt"] = RewardTermCfg(func=foot_tilt_cost, weight=-5.0)
    rw["feet_lifted"] = RewardTermCfg(func=feet_lifted, weight=-2.0, params={"sensor_name": "feet_ground_contact"})
    rw["feet_moved"] = RewardTermCfg(func=feet_moved, weight=-10.0)
    rw["target_overrun"] = RewardTermCfg(func=target_overrun, weight=-3.0)
    rw.pop("foot_slip", None)  # gated on a walk command: always 0 here

    for k in ("command_vel", "standing_envs", "look_range", "action_rate_weight"):
        cfg.curriculum.pop(k, None)
    if not play:
        cfg.curriculum["placement"] = CurriculumTermCfg(func=place_curriculum, params={"stages": PLACE_STAGES})
    else:
        cfg.curriculum = {}
    # exact coat-touch table (pick_v13 brushed the coat with the front thighs 17% of the time; the thigh has no collision geom)
    from microdog.tasks import mdp as _qh
    cfg.rewards["coat_touch"] = RewardTermCfg(func=_qh.coat_touch, weight=-3.0)
    if "self_collisions" in cfg.rewards:
        cfg.rewards["self_collisions"].weight = -3.0  # v18: the table has a 1-cell margin that the clean move grazes (exact check: 0 hits)
    _v19(cfg, play)
    return cfg


def _v19(cfg, play):
    from mjlab.managers import TerminationTermCfg
    from mjlab_microduck.tasks import mdp as duck_mdp
    act = cfg.actions["joint_pos"]
    sc = dict(act.scale)
    for k in list(sc):
        if sc[k] == 0.25: sc[k] = 1.0                       # crouch needs up to 2.1 rad (rear knee); std 0.3
    sc[r"^(neck_pitch|head_pitch)$"] = 1.0; sc[r"^(head_yaw|head_roll)$"] = 0.3
    act.scale = sc
    rw = cfg.rewards
    rw.pop("beak_pitch", None)                              # beak angle is the policy's choice
    rw.pop("body_twist", None)
    rw["body_pose"] = RewardTermCfg(func=v19_body_cost, weight=-20.0)
    rw["foot_tilt"] = RewardTermCfg(func=v19_foot_tilt, weight=-20.0)    # v18b tilted soles 24 deg under -5; 6 deg deadband
    rw["feet_lifted"].weight = -5.0
    rw["feet_moved"] = RewardTermCfg(func=v19_feet_moved, weight=-60.0)  # 3 mm deadband (-20 was too weak for a 2-3 cm slide)
    rw["coat_touch"].weight = -1.0; rw["self_collisions"].weight = -1.0  # margin-only signals, -3 cost the clean move 12.8
    rw["terminated"] = RewardTermCfg(func=mdp.is_terminated, weight=-1000.0)  # ending the episode must not pay
    legs = SceneEntityCfg("robot", joint_names=(LEG_JOINTS_EXPR,))
    rw["stand_after"] = RewardTermCfg(func=return_stand, weight=2.0, params={"std": 0.3, "asset_cfg": legs})
    head = SceneEntityCfg("robot", joint_names=(LOOK_JOINTS_EXPR,))
    rw["head_after"] = RewardTermCfg(func=return_stand, weight=1.5, params={"std": 0.3, "asset_cfg": head})
    cfg.terminations["bad_pose"] = TerminationTermCfg(func=v19_bad_pose)
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
        name="body_floor", primary=ContactMatch(mode="geom", entity="robot", pattern=V19C_BODY_FLOOR_PATTERN),
        secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found",), reduce="none", num_slots=1),)
    rw["leg_mirror"] = RewardTermCfg(func=leg_mirror, weight=-1.0)
    rw["body_floor"] = RewardTermCfg(func=body_floor, weight=-1.0)
    rw["head_side"] = RewardTermCfg(func=head_side, weight=-20.0)
    rw["head_after"].weight = 3.0
    rw["self_collisions"].weight = -2.0
    rw["sock_pushed"].weight = -60.0
    if not play:  # ramp the new weights in over it 1300-1400 (step counter restored on resume)
        S = STEPS
        for name, w0, w1 in (("foot_tilt", -20, -60), ("feet_moved", -60, -100), ("feet_lifted", -5, -10), ("body_pose", -20, -40),
                             ("dof_pos_limits", -1, -10), ("leg_mirror", 0, -10), ("body_floor", 0, -5)):
            st = [{"step": 0, "weight": float(w0)}] + [{"step": (1300 + 25 * j) * S, "weight": w0 + (w1 - w0) * j / 4} for j in range(1, 5)]
            cfg.curriculum[f"{name}_ramp"] = CurriculumTermCfg(func=duck_mdp.reward_weight, params={"reward_name": name, "weight_stages": st})
    rw["leg_folded"] = RewardTermCfg(func=leg_folded, weight=-15.0)
    rw["head_hold"] = RewardTermCfg(func=head_hold, weight=-20.0)
    rw["stand_after"].weight = 6.0
    if not play:  # ramp over it 1500-1575
        for name, w0, w1 in (("leg_folded", 0.0, -15.0), ("head_hold", 0.0, -20.0), ("stand_after", 2.0, 6.0)):
            st = [{"step": 0, "weight": w0}] + [{"step": (1500 + 25 * j) * STEPS, "weight": w0 + (w1 - w0) * j / 3} for j in range(1, 4)]
            cfg.curriculum[f"{name}_ramp"] = CurriculumTermCfg(func=duck_mdp.reward_weight, params={"reward_name": name, "weight_stages": st})
    if not play:
        S = STEPS
        cfg.curriculum["placement"].params["stages"] = V19_PLACE_STAGES
        cfg.curriculum["scaffold"] = CurriculumTermCfg(func=v19_scaffold, params={"fade": V19_FADE})
        for name, w in (("ref_legs", 3.0), ("ref_head", 2.0)):   # the clean move as a hint, faded with the scaffold
            st = [{"step": 0, "weight": w}] + [{"step": it * S, "weight": w * v19_k(it)} for it in range(225, 1001, 25)]
            cfg.curriculum[f"{name}_fade"] = CurriculumTermCfg(func=duck_mdp.reward_weight, params={"reward_name": name, "weight_stages": st})


def microdog_pick_runner_cfg():
    rl = microdog_ppo_runner_cfg()
    rl.experiment_name = "microdog_pick"
    rl.max_iterations = 1300
    rl.actor.distribution_cfg = {**rl.actor.distribution_cfg, "init_std": 0.3}
    rl.algorithm.entropy_coef = 0.005
    rl.algorithm.learning_rate, rl.algorithm.desired_kl, rl.algorithm.entropy_coef = 1e-4, 0.005, 0.001
    return rl
