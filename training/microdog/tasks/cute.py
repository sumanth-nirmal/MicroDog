"""MicroDog CUTE task: follow the scripted cute moves (microdog/cute_clips.py) with real physics.
Joint target = the scripted angle + a small learned correction (the policy only has to add balance), clamped off the stops.
Works for planted, stepping and two-legged moves: the reference holds body path, feet and joints. MICRODOG_CUTE = comma list of moves."""
from __future__ import annotations
import math, os
from dataclasses import dataclass
from pathlib import Path
import mujoco, numpy as np, torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul, yaw_quat
from microdog.robot.build import STAND_H
from microdog.robot.constants import LEG_JOINTS_EXPR
from microdog.tasks import mdp as qh_mdp
from microdog.tasks.walk import LOOK_JOINTS_EXPR, MOUTH_EXPR, microdog_ppo_runner_cfg, microdog_walk_env_cfg

PUSH = float(os.environ.get("MICRODOG_CUTE_PUSH", ".12"))  # m/s; the two-legged stand started at .05
ALL_CLIPS = "waddle,realduck,bow"  # the clips in robot/cute
CLIPS = Path(__file__).parents[1] / "robot" / "cute"; DT = .02; LEGS = ("FL", "FR", "RL", "RR"); AHEAD = (5, 15); SPEED_CAP = 14.2; HOLD = .5


def load_clip(name):
    """root pos/quat, joints, feet, foot contact per 20 ms; eased back to the stand pose at the end, then a short hold."""
    from microdog.robot.poses import _model
    m, stand, _, names = _model(); q = np.load(CLIPS / f"{name}.npz")["q"].copy(); end = q[-1].copy(); home = stand.copy(); home[:2] = end[:2]
    y = math.atan2(2 * (end[3] * end[6] + end[4] * end[5]), 1 - 2 * (end[5] ** 2 + end[6] ** 2)); home[3:7] = [math.cos(y / 2), 0, 0, math.sin(y / 2)]
    if np.abs(end[7:] - home[7:]).max() > .02:
        n = int(1.2 / DT); u = .5 - .5 * np.cos(np.pi * np.arange(1, n + 1) / n); q = np.concatenate([q, (1 - u)[:, None] * end + u[:, None] * home])
    q = np.concatenate([q, np.repeat(q[-1:], int(HOLD / DT), 0)]); q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    for i in range(1, len(q)):
        if q[i, 3:7] @ q[i - 1, 3:7] < 0: q[i, 3:7] *= -1
    d = mujoco.MjData(m); F = np.zeros((len(q), 4, 3)); low = np.zeros((len(q), 4)); gm = [m.geom(f"{l}_foot_collision").id for l in LEGS]; V = [m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] for k in m.geom_dataid[gm]]
    for i in range(len(q)): d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d); F[i] = [d.site(f"{l}_foot").xpos for l in LEGS]; low[i] = [(v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2] for g, v in zip(gm, V)]
    return q, F, low < .005, names  # lowest point of the sole, so a foot resting on its heel counts as down


class CuteCommand(CommandTerm):
    cfg: "CuteCommandCfg"
    def __init__(s, cfg, env):
        super().__init__(cfg, env); s.robot = r = env.scene["robot"]; D = s.device; n = s.num_envs; s.clip_names = cfg.moves.split(","); Q, F, C, st, ln = [], [], [], [], []; o = 0
        for c in s.clip_names: q, f, ct, names = load_clip(c); Q.append(q); F.append(f); C.append(ct); st.append(o); ln.append(len(q)); o += len(q)
        t = lambda x: torch.tensor(np.concatenate(x), device=D, dtype=torch.float32); Q = t(Q); order = [names.index(j.split("/")[-1]) for j in r.joint_names]
        s.P, s.R, s.J, s.F, s.C = Q[:, :3], Q[:, 3:7], Q[:, 7:][:, order], t(F), t(C); s.st, s.ln = torch.tensor(st, device=D), torch.tensor(ln, device=D); s.V = torch.zeros_like(s.J); s.PV = torch.zeros_like(s.P); s.YV = torch.zeros(len(Q), device=D)
        yaw = lambda w: torch.atan2(2 * (w[:, 0] * w[:, 3] + w[:, 1] * w[:, 2]), 1 - 2 * (w[:, 2] ** 2 + w[:, 3] ** 2)); s.yaw = yaw
        for a, b in zip(st, ln):
            z = slice(a, a + b); s.V[z] = torch.gradient(s.J[z], spacing=DT, dim=0)[0]; s.PV[z] = torch.gradient(s.P[z], spacing=DT, dim=0)[0]; dy = torch.diff(yaw(s.R[z]), append=yaw(s.R[z])[-1:]); s.YV[z] = torch.atan2(torch.sin(dy), torch.cos(dy)) / DT
        down = torch.tensor([0., 0., -1.], device=D).expand(len(Q), 3); s.G = quat_apply_inverse(s.R, down); s.clip = torch.zeros(n, dtype=torch.long, device=D); s.frame = torch.zeros(n, dtype=torch.long, device=D)
        s.o = torch.zeros(n, 3, device=D); s.oq = torch.zeros(n, 4, device=D); s.oq[:, 0] = 1; s.default = r.data.default_joint_pos.clone(); s.foot_ids = [r.find_sites(f"{l}_foot")[0][0] for l in LEGS]
        import re
        s.leg = [i for i, x in enumerate(r.joint_names) if re.match(LEG_JOINTS_EXPR, x)]; s.head = [i for i, x in enumerate(r.joint_names) if re.match(LOOK_JOINTS_EXPR, x)]; s.force = None
        for k in ("leg_err", "head_err", "tilt_err", "root_err"): s.metrics[k] = torch.zeros(n, device=D)
        s.obs = torch.zeros(n, s.J.shape[1] * (1 + len(AHEAD)) + 6, device=D)
    @property
    def command(s): return s.obs
    def idx(s, ahead=0): return s.st[s.clip] + torch.minimum(s.frame + ahead, s.ln[s.clip] - 1)
    def _start(s, ids):
        """Next clip starts from wherever the robot stands now."""
        s.clip[ids] = torch.randint(len(s.st), (len(ids),), device=s.device) if s.force is None else s.force; s.frame[ids] = 0; h = yaw_quat(s.robot.data.root_link_quat_w[ids]); s.oq[ids] = h; s.o[ids] = s.robot.data.root_link_pos_w[ids] * torch.tensor([1., 1., 0.], device=s.device)
    def _resample_command(s, ids):
        """Reset: drop the robot into a random moment of a move (so the hard middle is practised from the start)."""
        n = len(ids); D = s.device; s.clip[ids] = torch.randint(len(s.st), (n,), device=D) if s.force is None else s.force
        rnd = (torch.rand(n, device=D) * (s.ln[s.clip[ids]] - 10)).long(); s.frame[ids] = torch.where(torch.rand(n, device=D) < s.cfg.mid, rnd, 0); z = torch.zeros(n, device=D); s.oq[ids] = quat_from_euler_xyz(z, z, torch.rand(n, device=D) * 2 * math.pi)
        s.o[ids] = s._env.scene.env_origins[ids]; i = s.idx()[ids]; p = s.o[ids] + quat_apply(s.oq[ids], s.P[i]); p[:, 2] += .002
        s.robot.write_root_link_pose_to_sim(torch.cat([p, quat_mul(s.oq[ids], s.R[i])], 1), env_ids=ids); v = torch.zeros(n, 6, device=D); v[:, :3] = quat_apply(s.oq[ids], s.PV[i]); v[:, 5] = s.YV[i]; s.robot.write_root_link_velocity_to_sim(v, env_ids=ids)
        jl = s.robot.data.soft_joint_pos_limits[ids]; j = s.J[i] + .03 * torch.randn(n, s.J.shape[1], device=D); s.robot.write_joint_state_to_sim(torch.maximum(torch.minimum(j, jl[..., 1] - .06), jl[..., 0] + .06), s.V[i], env_ids=ids); s._fill()
    def _update_command(s):
        s.frame += 1; d = (s.frame >= s.ln[s.clip]).nonzero().flatten()
        if len(d): s._start(d)
        s._fill()
    def _fill(s):
        i = s.idx(); loc = quat_apply_inverse(yaw_quat(s.R[i]), s.PV[i]); s.obs[:] = torch.cat([s.J[i] - s.default] + [s.J[s.idx(a)] - s.default for a in AHEAD] + [s.G[i], loc[:, :2], s.YV[i][:, None]], 1)
    def world(s):
        i = s.idx(); return s.o + quat_apply(s.oq, s.P[i]), quat_mul(s.oq, s.R[i]), s.o[:, None] + quat_apply(s.oq[:, None].expand(-1, 4, -1), s.F[i])
    def _update_metrics(s):
        i = s.idx(); q = s.robot.data.joint_pos; s.metrics["leg_err"] = (q - s.J[i])[:, s.leg].abs().mean(1); s.metrics["head_err"] = (q - s.J[i])[:, s.head].abs().mean(1); s.metrics["tilt_err"] = tilt_dev(s._env); s.metrics["root_err"] = (s.world()[0] - s.robot.data.root_link_pos_w)[:, :2].norm(dim=1)


@dataclass(kw_only=True)
class CuteCommandCfg(CommandTermCfg):
    moves: str = ALL_CLIPS
    mid: float = .7  # share of resets that start inside a move
    def build(self, env): return CuteCommand(self, env)


class CuteAction(JointPositionAction):
    """target = scripted angle + scale * action, clamped 0.06 rad inside the soft limits (same clamp must run on the robot)."""
    def process_actions(self, actions):
        super().process_actions(actions); c = _c(self._env)
        if not hasattr(self, "_lo"): sl = self._entity.data.soft_joint_pos_limits[0, self._target_ids]; self._lo, self._hi = sl[:, 0] + .06, sl[:, 1] - .06
        self._processed_actions = torch.maximum(torch.minimum(c.J[c.idx()][:, self._target_ids] + self._raw_actions * self._scale, self._hi), self._lo)
class CuteActionCfg(JointPositionActionCfg):
    def build(self, env): return CuteAction(self, env)


def _c(env) -> CuteCommand: return env.command_manager.get_term("cute")
def tilt_dev(env):
    c = _c(env); g = c.G[c.idx()]; b = env.scene["robot"].data.projected_gravity_b; return torch.acos(((g * b).sum(1) / b.norm(dim=1).clamp(min=1e-6)).clamp(-1, 1))
def r_joints(env, std, part):
    c = _c(env); i = getattr(c, part); return torch.exp(-((c.robot.data.joint_pos - c.J[c.idx()])[:, i] ** 2).mean(1) / std ** 2)
def r_joint_vel(env, std, part):
    c = _c(env); i = getattr(c, part); return torch.exp(-((c.robot.data.joint_vel - c.V[c.idx()])[:, i] ** 2).mean(1) / std ** 2)
def r_tilt(env, std): return torch.exp(-tilt_dev(env) ** 2 / std ** 2)
def r_height(env, std): c = _c(env); return torch.exp(-(c.world()[0] - c.robot.data.root_link_pos_w)[:, 2] ** 2 / std ** 2)
def r_root(env, std): c = _c(env); return torch.exp(-((c.world()[0] - c.robot.data.root_link_pos_w)[:, :2] ** 2).sum(1) / std ** 2)
def yaw_err(env): c = _c(env); e = c.yaw(c.world()[1]) - c.yaw(c.robot.data.root_link_quat_w); return torch.atan2(torch.sin(e), torch.cos(e))
def r_yaw(env, std): return torch.exp(-yaw_err(env) ** 2 / std ** 2) * (_c(env).G[_c(env).idx()][:, 2] < -.6)  # yaw means nothing when it stands upright
def r_travel(env, std):
    """body velocity over the floor vs the script's, so stepping in place does not pay"""
    c = _c(env); return torch.exp(-((quat_apply(c.oq, c.PV[c.idx()]) - c.robot.data.root_link_lin_vel_w)[:, :2] ** 2).sum(1) / std ** 2)
def r_feet(env, std): c = _c(env); return torch.exp(-((c.world()[2] - c.robot.data.site_pos_w[:, c.foot_ids]) ** 2).sum(2).mean(1) / std ** 2)
def r_contact(env, sensor_name): c = _c(env); return ((env.scene[sensor_name].data.found[:, :4] > 0).float() == c.C[c.idx()]).float().mean(1)
def p_slide(env, sensor_name): c = _c(env); return ((c.robot.data.site_lin_vel_w[:, c.foot_ids, :2] ** 2).sum(2) * (env.scene[sensor_name].data.found[:, :4] > 0)).sum(1)
def p_speed(env): return (_c(env).robot.data.joint_vel.abs() - SPEED_CAP).clamp(min=0).square().sum(1)
def t_lost(env, tilt=math.radians(40), height=.05, raised=.025, drift=.10):
    """too far from the script: tilt, height (tighter while the script stands tall, so crouching ends the episode), or left behind"""
    c = _c(env); p = c.world()[0]; e = (p - c.robot.data.root_link_pos_w); lim = torch.where(c.P[c.idx()][:, 2] > STAND_H[True] + .03, raised, height); return (tilt_dev(env) > tilt) | (e[:, 2].abs() > lim) | (e[:, :2].norm(dim=1) > drift)
def o_priv(env):
    c = _c(env); p, _, f = c.world(); q = yaw_quat(c.robot.data.root_link_quat_w); y = yaw_err(env); return torch.cat([quat_apply_inverse(q, p - c.robot.data.root_link_pos_w), torch.sin(y)[:, None], torch.cos(y)[:, None], quat_apply_inverse(q[:, None].expand(-1, 4, -1), f - c.robot.data.site_pos_w[:, c.foot_ids]).flatten(1), c.C[c.idx()], (c.frame / c.ln[c.clip])[:, None], torch.nn.functional.one_hot(c.clip, len(c.st)).float()], 1)


def microdog_cute_env_cfg(play: bool = False, moves: str = ""):
    cfg = microdog_walk_env_cfg(play=play); cfg.episode_length_s = 20.; old = cfg.actions["joint_pos"]
    kw = {k: getattr(old, k) for k in old.__dataclass_fields__}; kw.update(actuator_names=(LEG_JOINTS_EXPR, LOOK_JOINTS_EXPR, MOUTH_EXPR), scale={LEG_JOINTS_EXPR: .35, LOOK_JOINTS_EXPR: .35, MOUTH_EXPR: 0.}); cfg.actions["joint_pos"] = CuteActionCfg(**kw)
    for k in ("hold_mouth", "reset_base", "reset_robot_joints"): cfg.events.pop(k, None)
    tw = cfg.commands["twist"]; tw.rel_standing_envs, tw.rel_turn_in_place_envs = 1., 0.; tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0., 0.); cfg.commands["head_pose"].zero_command_prob = 1.
    cfg.commands["cute"] = CuteCommandCfg(resampling_time_range=(1e9, 1e9), moves=moves or os.environ.get("MICRODOG_CUTE", ALL_CLIPS), mid=0. if play else .7)
    for g in ("actor", "critic"):
        for k in ("command", "head_command"): cfg.observations[g].terms.pop(k, None)
        cfg.observations[g].terms["cute"] = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "cute"})
    cfg.observations["critic"].terms["cute_priv"] = ObservationTermCfg(func=o_priv)
    if "push_robot" in cfg.events: cfg.events["push_robot"].params["velocity_range"] = {"x": (-PUSH, PUSH), "y": (-PUSH, PUSH)}; cfg.events["push_robot"].interval_range_s = (3., 7.)
    rw = cfg.rewards
    for k in list(rw):
        if k not in ("self_collisions", "action_rate_l2"): rw.pop(k)
    rw["self_collisions"].weight = -1.
    T = lambda f, w, **p: RewardTermCfg(func=f, weight=w, params=p); s = "feet_ground_contact"
    rw["legs"], rw["head"] = T(r_joints, 1.5, std=.2, part="leg"), T(r_joints, 2.5, std=.12, part="head"); rw["head_vel"] = T(r_joint_vel, .5, std=1.5, part="head")
    rw["tilt"], rw["height"], rw["root"], rw["yaw"] = T(r_tilt, 2., std=.12), T(r_height, 1., std=.012), T(r_root, 1., std=.04), T(r_yaw, 1.5, std=.12)
    rw["travel"] = T(r_travel, 2., std=.04); rw["feet"], rw["contact"] = T(r_feet, 1.5, std=.02), T(r_contact, 1., sensor_name=s); rw["slide"], rw["speed"] = T(p_slide, -5., sensor_name=s), T(p_speed, -.02)
    rw["coat_touch"] = RewardTermCfg(func=qh_mdp.coat_touch, weight=-1.); rw["terminated"] = RewardTermCfg(func=mdp.is_terminated, weight=-200.); rw["action_rate_l2"].weight = -.1
    cfg.terminations.pop("fell_over", None); cfg.terminations["lost"] = TerminationTermCfg(func=t_lost); cfg.curriculum = {}
    return cfg


def microdog_cute_runner_cfg():
    rl = microdog_ppo_runner_cfg(); rl.experiment_name = "microdog_cute"; rl.max_iterations = 1500; rl.save_interval = 100; rl.algorithm.entropy_coef = .003; rl.actor.distribution_cfg = {"class_name": "GaussianDistribution", "init_std": .4, "std_type": "scalar"}
    return rl
