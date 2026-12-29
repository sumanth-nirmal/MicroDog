"""MicroDog-Kick: walk straight ahead while kicking a ball along, one front foot after the other.

The ball is Micro Duck's own kicking ball (70 mm, 15 g) with real physics, on a different floor for every robot. The policy is
paid for the goal: the ball runs ahead, the next kick comes from the other foot, and the dog walks straight at the asked speed.
A small extra reward follows an example kick (KICK_T/X/Z) while the ball is within reach. Start from a trained walking policy.

Actor = the walking inputs + ball position (3) and relative velocity (2) in the heading frame + which foot touched last (2)
+ heading error (1) + kick timing (5). SIM ONLY for now: a real robot would need its camera to see the ball.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from microdog.tasks import mdp as qh_mdp
from microdog.tasks import mirror
from microdog.tasks.walk import STEPS, microdog_ppo_runner_cfg, microdog_walk_env_cfg

# ---- the ball
R = .035                    # m, ball radius
DRAG, DAMP = (.10, .30), (.3, .6)  # per robot: slowdown m/s2 (hard floor .. short carpet; Pollen notes ~.18), contact damping (bounce ~.5 .. .25)
DECEL = .2                  # m/s2, slowdown where the floor is not randomized
LOSS_COST = ((0, 99., -4.), (300, 2., -6.))  # (from iteration, only once losses per 10 s are under this, cost per lost ball), never goes back

# ---- the task. All x are ahead of the torso origin; the front toes are at .096 when standing
SPEEDS = ((0, (.40, .50)),)  # (from iteration, forward command m/s)
SPOT = .23                  # m, where the ball should be on average
BAND = (.11, .05)           # m around SPOT (ahead/behind, sideways) with full ball_front pay
LOST_X, LOST_Y = (.10, .60), .16  # closer (= between or under the feet), further or wider: lost, put back in front
TOE = .113                  # m the ball must be ahead for a touch to count as a kick (hit by the toe, not between the feet)
HITX, OUT = .131, .018      # m, where the toe meets the ball: ahead, and to the outside of its middle
SWING = (.15, .3)           # m/s forward speed of the kicking foot over the body: no extra pay below, full pay .3 above that
RUN_MIN = .03               # m the ball must have run ahead since the last kick before it pays
GAP = .6                    # s between paid kicks
LANE = .035                 # m, sideways line of each front foot
FRESH = .15                 # pay share of a fresh ball's first kick: kicking balls away for new ones must not pay
CATCH = 2.2                 # s in which the dog should catch up with a kicked ball: longer means softer kicks

# ---- the example kick: time s, foot x ahead of its place under the hip (m), foot height (m): leg back, fast swing through the ball, follow-through, down
KICK_T, KICK_X, KICK_Z = (0., .12, .14, .34, .40, .50), (0., -.035, -.035, .05, .055, .01), (0., .026, .018, .008, .03, 0.)  # peak ~.64 m/s over the body
KICK_HIT, KICK_END, KICK_REST = .24, .50, .25  # s: when the toe should meet the ball, end, shortest time to the next one

@requires_model_fields("geom_friction", "geom_solref")
def ball_floor(env, env_ids):
    """a different floor and bounce for every robot; never tuned to the move"""
    c = SceneEntityCfg("ball", geom_names=("ball",)); c.resolve(env.scene); g = env.scene["ball"].indexing.geom_ids[c.geom_ids][0]; n = env.num_envs; u = lambda a, b: a + (b - a) * torch.rand(n, device=env.device)
    env.ball_decel = u(*DRAG); m = env.sim.model; m.geom_friction[:, g, 0] = u(.4, .9); m.geom_friction[:, g, 2] = env.ball_decel * R / (.6 * 9.81); m.geom_solref[:, g, 0] = .02; m.geom_solref[:, g, 1] = u(*DAMP)

def ball_spec():
    """Micro Duck's kicking ball, with rolling resistance"""
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_BALL_XML
    s = mujoco.MjSpec.from_file(str(MICRODUCK_BALL_XML)); g = s.geom("ball_geom"); g.name = "ball"; s.body("ball").pos = [0, 0, 0]
    g.condim, g.priority, g.solref = 6, 2, [.02, .4]; g.friction = [.5, .005, .0011]
    return s

def table(t, xs, ys):
    y = torch.zeros_like(t) + ys[0]
    for a, b, p, q in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        k = torch.clamp((t - a) / (b - a), 0, 1); y = torch.where(t >= a, p + (q - p) * k * k * (3 - 2 * k), y)
    return y

def wrap(a): return torch.atan2(torch.sin(a), torch.cos(a))

class Kick(CommandTerm):
    """Ball placement at resets, and bookkeeping of touches and kicks (updated once per control step, before the rewards)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env); n, dv = self.num_envs, self.device
        self.robot, self.ball = env.scene["robot"], env.scene["ball"]
        self.feet = [self.robot.find_sites(f"{l}_foot")[0][0] for l in ("FL", "FR")]; self.pending = torch.ones(n, dtype=torch.bool, device=dv); self.last = torch.zeros(n, device=dv)  # +1 left foot touched last, -1 right, 0 none yet
        self.t_pass = torch.full((n,), 9., device=dv); self.t_touch = torch.zeros(n, device=dv)
        self.paid = torch.zeros(n, device=dv); self.both = torch.zeros(n, device=dv); self.vx = torch.zeros(n, device=dv)
        self.p = torch.zeros(n, 3, device=dv); self.v = torch.zeros(n, 2, device=dv); self.tick = -1; self.n_pass = torch.zeros(n, device=dv); self.n_lost = torch.zeros(n, device=dv); self.hold = torch.zeros(n, 2, device=dv); self.stage = 0; self.loss_ema = 10.; self.off = torch.zeros(n, device=dv)
        for k in ("passes_per_s", "ball_off_cm", "speed", "held_by_both", "foot_resting", "losses_per_10s"): self.metrics[k] = torch.zeros(n, device=dv)
        z = lambda: torch.zeros(self.num_envs, device=self.device); self.x_kick, self.far, self.h0, self.vy, self.t_kick, self.best, self.armed, self.prev, self.vball = (z() for _ in range(9)); nm = list(dict.fromkeys(q.primary_name for q in env.scene['ball_touch']._slots)); self.lcol, self.rcol = [[i for i, q in enumerate(nm) if s in q] for s in ('FL', 'FR')]; print('ball touch columns', nm, self.lcol, self.rcol); assert len(self.lcol) == len(self.rcol) > 0; self.done = z(); self.lat0 = z(); jn = self.robot.joint_names; self.jl = [jn.index(f'{a}L_{k}') for a in 'FR' for k in ('hip_roll', 'hip_pitch', 'knee', 'ankle')]; self.jr = [jn.index(f'{a}R_{k}') for a in 'FR' for k in ('hip_roll', 'hip_pitch', 'knee', 'ankle')]; self.jh = jn.index('head_yaw'); self.asym = torch.zeros(self.num_envs, 9, device=self.device); self.lat, self.mid, self.power, self.dab, self.kicks, self.chain = (z() for _ in range(6)); self.swing = torch.zeros(self.num_envs, 2, device=self.device); self.kt, self.kside, self.ky, self.ferr, self.n_try = z() + 9., z(), z(), z(), z(); self.hitw, self.hit0, self.n_hit = z(), z(), z(); self.aimq, self.q_last, self.lead_last = z(), z(), z(); self.fid = [self.robot.find_sites(f"{l}_foot")[0][0] for l in ("FL", "FR")]
        for k in ("ball_ahead_cm", "heading_off_deg", "sideways_speed", "kick_foot_speed", "kick_path_off_cm", "kick_tries_per_s", "kick_hit_share", "kick_aim", "kick_lead_cm", "chain"): self.metrics[k] = z()

    @property
    def command(self): return torch.cat([self.p, self.v, (self.last > 0).float()[:, None], (self.last < 0).float()[:, None]], 1)

    def _turn(self, w):  # world xy -> heading frame
        h = self.robot.data.heading_w; c, s = torch.cos(h), torch.sin(h); return torch.stack([c * w[:, 0] + s * w[:, 1], -s * w[:, 0] + c * w[:, 1]], 1)

    def where(self):
        d = self.ball.data.root_link_pos_w - self.robot.data.root_link_pos_w; q = self._turn(d); return torch.stack([q[:, 0] - SPOT, q[:, 1], self.ball.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2] - R], 1)

    def lost(self): x = self.p[:, 0] + SPOT; return (x < LOST_X[0]) | (x > LOST_X[1]) | (self.p[:, 1].abs() > LOST_Y)

    def herr(self): return wrap(self.robot.data.heading_w - self.h0)

    def steer(self):  # heading error, plus a turn back to the start line (1 rad per m, 14 deg at most). A real robot counts its steps for this
        return self.herr() + torch.clamp(self.lat - self.lat0, -.25, .25)

    def update(self):
        if self.tick == self._env.common_step_counter: return
        self.tick = self._env.common_step_counter; dt = self._env.step_dt
        self.p = self.where(); self.v = self._turn(self.ball.data.root_link_lin_vel_w - self.robot.data.root_link_lin_vel_w); vb = self._turn(self.robot.data.root_link_lin_vel_w)
        self.vx = .9 * self.vx + .1 * vb[:, 0]; self.vy = .95 * self.vy + .05 * vb[:, 1]; w = self.robot.data.root_link_pos_w; self.lat = -torch.sin(self.h0) * w[:, 0] + torch.cos(self.h0) * w[:, 1]; self.mid = torch.where(self.pending, self.lat, self.mid + (dt / 2.) * (self.lat - self.mid))
        q = self.robot.data.joint_pos - self.robot.data.default_joint_pos; self.asym += (dt / 2.) * (torch.cat([q[:, self.jl] + q[:, self.jr], q[:, self.jh:self.jh + 1]], 1) - self.asym)  # 2 s average: left leg minus right leg (mirrored joints have opposite signs), and the head's turn
        hit = (self._env.scene["ball_touch"].data.force_history.norm(dim=-1) > .02).any(-1); L, Rr = hit[:, self.lcol].any(1), hit[:, self.rcol].any(1); hit = torch.stack([L, Rr], 1)
        lost = self.lost(); self.n_lost += lost; self.loss_ema += .001 * (10 * lost.float().mean().item() / dt - self.loss_ema); self.off = torch.where(lost, .3, self.off - dt)
        self.hold = torch.where(hit, self.hold + dt, 0.); self.both = (L & Rr).float(); self.t_pass += dt; self.t_touch += dt
        x = self.p[:, 0] + SPOT; self.far = torch.maximum(self.far, x); self.t_kick += dt; side = L.float() - Rr.float(); touch = side != 0; toe = touch & (x > TOE)
        self.vball = self._turn(self.ball.data.root_link_lin_vel_w)[:, 0]
        # a kick starts at a toe touch (>= GAP after the last one started) and is paid as the ball runs ahead of where it was hit
        new = toe & (self.t_kick >= GAP); self.armed = torch.where(new, side, self.armed); self.best = torch.where(new, 0., self.best); self.t_kick = torch.where(new, 0., self.t_kick)
        fv = torch.stack([self._turn(self.robot.data.site_lin_vel_w[:, i])[:, 0] for i in self.fid], 1) - vb[:, :1]; self.swing = torch.maximum(fv, self.swing - 8. * dt)  # forward speed of each front foot over the body, remembered ~.1 s (the hit slows it)
        self.power = torch.where(new, torch.clamp((torch.where(side > 0, self.swing[:, 0], self.swing[:, 1]) - SWING[0]) / SWING[1], 0, 1), self.power); self.dab = (touch & (self.t_kick > .1)).float()
        w = self._turn(self.ball.data.root_link_lin_vel_w); V = w.norm(dim=1).clamp(min=.05); vr = self.vx.clamp(min=.1); ux = (w[:, 0] / V).clamp(min=.2); rel = (w[:, 0] - vr).clamp(min=0)
        dec = getattr(self._env, 'ball_decel', DECEL); peak, aim_w = HITX + dec * CATCH ** 2 / 8, .15 if self._env.common_step_counter < 400 * STEPS else .08; lead = rel ** 2 / (2 * dec * ux); tc = 2 * rel / (dec * ux); d = torch.where(tc < V / dec, V * tc - .5 * dec * tc ** 2, V ** 2 / (2 * dec)); ycatch = self.p[:, 1] + w[:, 1] / V * d
        now = (self.armed != 0) & (self.t_kick >= .1 - 1e-4) & (self.t_kick < .1 + dt - 1e-4) & (self.off <= 0); aimq = torch.exp(-((x + lead - peak) / aim_w) ** 2 - ((ycatch + LANE * self.armed) / .05) ** 2)
        self.aimq = aimq * now * torch.where(self.armed == -self.prev, 1., .25); self.q_last = torch.where(now, aimq, self.q_last); self.lead_last = torch.where(now, lead, self.lead_last)
        self.kt = self.kt + dt; turn = next_side(self); turn = torch.where(self.p[:, 1] * turn < -.025, -turn, turn); gapx = x - HITX; close = self.vx - self.vball; ttc = gapx / torch.clamp(close, min=.05)  # s until the toe can hit the ball
        go = (self.kt > KICK_END + KICK_REST) & (close > .05) & (ttc < KICK_HIT) & (gapx > .005) & (self.off <= 0)
        self.kt = torch.where(go, torch.clamp(KICK_HIT - ttc, 0, KICK_HIT), self.kt); self.hitw = torch.where(go, 0., torch.where((self.kt < KICK_END) & (side == self.kside), 1., self.hitw)); self.n_hit += (self.hitw > 0) & (self.hit0 == 0); self.hit0 = self.hitw.clone(); self.kside = torch.where(go, turn, self.kside); self.n_try += go
        aim = torch.clamp(self.p[:, 1] * self.kside + OUT, .015, .065) * self.kside; self.ky = torch.where(self.kt < KICK_HIT, aim, self.ky)  # the foot goes to where the ball is, on its own side
        ft = self.robot.data.site_pos_w[:, self.fid] - self.robot.data.root_link_pos_w[:, None]; j = (self.kside < 0).long(); n_ = torch.arange(len(j), device=self.device); f = ft[n_, j]; fxy = self._turn(f)
        tx = .062 + table(self.kt, KICK_T, KICK_X); tz = self.foot_z0 + table(self.kt, KICK_T, KICK_Z); fz = self.robot.data.site_pos_w[n_, torch.tensor(self.fid, device=self.device)[j], 2] - self._env.scene.env_origins[:, 2]
        self.ferr = ((fxy[:, 0] - tx) ** 2 + (fxy[:, 1] - self.ky) ** 2 + (fz - tz) ** 2)
        self.x_kick = torch.where(touch, x, self.x_kick); self.far = torch.where(touch, x, self.far)
        gain = torch.clamp((self.far - self.x_kick - RUN_MIN) / (.03 + .6 * getattr(self._env, 'ball_decel', DECEL) * CATCH ** 2 / 8 - RUN_MIN), 0, 1) * (self.armed != 0) * (self.off <= 0); up = torch.clamp(gain - self.best, min=0); full = self.armed == -self.prev
        self.paid = up * full * (.6 + .4 * self.power) * torch.where(self.chain > 0, 1., FRESH)  # only a kick by the other foot than the last good one pays
        good = (self.best < .5) & (self.best + up >= .5); self.kicks = self.kicks + good; self.best = self.best + up; self.n_pass += good & full; self.t_pass = torch.where(good & full, 0., self.t_pass)
        self.chain = torch.where(new, self.kicks, self.chain); self.done = torch.where(good, self.armed, self.done); self.prev = torch.where(new, self.done, self.prev)  # compared with the last good kicker at the time the kick started
        self.last = torch.where(touch, side, self.last); self.t_touch = torch.where(touch, 0., self.t_touch)

    foot_z0 = .0012

    @property
    def kicking(self): return (self.kt < KICK_END)

    def _update_metrics(self):
        
        t = torch.clamp(self._env.episode_length_buf * self._env.step_dt, min=.5); self.metrics["passes_per_s"] = self.n_pass / t
        self.metrics["ball_off_cm"] = 100 * self.p[:, :2].norm(dim=1); self.metrics["speed"] = self.vx.clone(); self.metrics["held_by_both"] = self.both.clone(); self.metrics["foot_resting"] = resting(self); self.metrics["losses_per_10s"] = 10 * self.n_lost / t
        self.metrics["kick_path_off_cm"] = 100 * torch.sqrt(self.ferr) * self.kicking / (self.kicking.float().mean() + 1e-6); self.metrics["kick_aim"] = self.q_last.clone(); self.metrics["kick_lead_cm"] = 100 * self.lead_last; self.metrics["chain"] = self.kicks.clone(); self.metrics["kick_hit_share"] = self.n_hit / torch.clamp(self.n_try, min=1); self.metrics["kick_tries_per_s"] = self.n_try / torch.clamp(self._env.episode_length_buf * self._env.step_dt, min=.5); self.metrics["kick_foot_speed"] = .25 + .5 * self.power; self.metrics["ball_ahead_cm"] = 100 * (self.p[:, 0] + SPOT); self.metrics["heading_off_deg"] = torch.rad2deg(self.herr().abs()); self.metrics["sideways_speed"] = self.vy.abs()

    def _update_command(self):
        new = self.pending.nonzero().flatten(); ids = (self.pending | self.lost()).nonzero().flatten()
        if len(new): self.h0[new] = self.robot.data.heading_w[new]; self.vy[new] = 0.; self.n_try[new] = 0.; self.n_hit[new] = 0.; w = self.robot.data.root_link_pos_w[new]; self.asym[new] = 0.; self.lat0[new] = self.lat[new] = self.mid[new] = -torch.sin(self.h0[new]) * w[:, 0] + torch.cos(self.h0[new]) * w[:, 1];
        self._env.command_manager.get_term("twist").vel_command_b[:, 2] = torch.clamp(-1.5 * self.steer(), -.6, .6)  # steer back to the start heading: walk_v13 alone curves ~100 deg in 10 s
        if not len(ids): return
        n = len(ids); u = lambda a: torch.empty(n, device=self.device).uniform_(-a, a); fx, y = SPOT + u(.03), u(.05)  # often right in front of one foot: a centred ball slips through the 6 cm gap
        sgn = torch.sign(torch.rand(n, device=self.device) - .5)  # pretend this foot (+1 left) kicked last
        y = -LANE * sgn + u(.015)  # in the lane of the foot whose turn it is
        r = self.robot.data.root_link_pos_w[ids]; h = self.robot.data.heading_w[ids]; c, s = torch.cos(h), torch.sin(h); pos = r.clone()
        pos[:, 0] += c * fx - s * y; pos[:, 1] += s * fx + c * y; pos[:, 2] = self._env.scene.env_origins[ids, 2] + R + .0005
        q = torch.zeros(n, 4, device=self.device); q[:, 0] = 1; self.ball.write_root_link_pose_to_sim(torch.cat([pos, q], 1), env_ids=ids); v = torch.clamp(self.vx[ids], 0, .6) + .10 + u(.05); vel = torch.zeros(n, 6, device=self.device); vel[:, 0] = v * c; vel[:, 1] = v * s; vel[:, 3] = -v * s / R; vel[:, 4] = v * c / R; self.ball.write_root_link_velocity_to_sim(vel, env_ids=ids)  # rolling ahead, as after a kick
        self.p[ids] = torch.stack([fx - SPOT, y, 0 * y], 1); self.v[ids] = torch.stack([v - self.vx[ids], 0 * v], 1); self.vball[ids] = v
        self.kicks[ids] = self.chain[ids] = 0.; self.done[ids] = self.prev[ids] = sgn; self.t_kick[ids] = 9.
        self.kt[ids] = 9.
        for b in (self.last, self.armed, self.best, self.paid, self.both, self.t_touch, self.hold): b[ids] = 0.
        self.p[ids, 1] = y; self.x_kick[ids] = self.far[ids] = fx; self.pending[ids] = False

    def _resample_command(self, ids):
        self.pending[ids] = True
        for b in (self.vx, self.n_pass, self.n_lost, self.off, self.t_pass): b[ids] = 0.


@dataclass(kw_only=True)
class KickCfg(CommandTermCfg):
    def build(self, env): return Kick(self, env)


def J(env): c = env.command_manager.get_term("ball"); c.update(); return c


def speed_ok(env):  # 1 at or above the commanded speed (smoothed over ~0.2 s), 0.2 when standing still
    c = J(env); v = env.command_manager.get_command("twist")[:, 0]; return .2 + .8 * torch.clamp((c.vx + .01) / (v + .01), 0, 1)
def passes(env): return J(env).paid * speed_ok(env) / env.step_dt   # /dt: weight 1 = one point per pass
def both_feet(env): return J(env).both                              # squeezing the ball between the feet
def idle_ball(env, after): return (J(env).t_pass > after).float()     # no real pass for a while
def resting(c): return (c.hold > .15).any(1).float()
def foot_resting(env): return resting(J(env))                       # a foot leaning on the ball / dragging it
def ball_up(env): return torch.clamp(J(env).p[:, 2] - .010, 0, .03) / .03  # hopping ball / standing on it
def too_fast(env): c = J(env); return torch.clamp(c.vx - env.command_manager.get_command("twist")[:, 0] - .02, 0, .04) / .04
def lost_cost(env): return J(env).lost().float() / env.step_dt
def fell_cost(env): return env.termination_manager.get_term("fell_over").float() / env.step_dt


def loss_cost_stage(env, env_ids):
    """raise the cost of a lost ball one stage at a time, and only when the robots already lose it rarely"""
    c = env.command_manager.get_term("ball"); k = c.stage + 1
    if k < len(LOSS_COST) and env.common_step_counter >= LOSS_COST[k][0] * STEPS and c.loss_ema < LOSS_COST[k][1]: c.stage = k
    env.reward_manager.get_term_cfg("ball_lost").weight = LOSS_COST[c.stage][2]; return {"cost": torch.tensor(LOSS_COST[c.stage][2]), "losses_per_10s": torch.tensor(float(c.loss_ema))}


def kick_obs(env):  # which leg kicks now and how far along the example kick is
    c = J(env); on = c.kicking.float(); a = 2 * math.pi * torch.clamp(c.kt / KICK_END, 0, 1); return torch.stack([on * c.kside, on * torch.sin(a), on * torch.cos(a), next_side(c), on * c.ky * 10], 1)
def kick_aim(env): return J(env).aimq / env.step_dt  # one-off, .1 s after the hit: the ball is on its way to the other foot
def kick_form(env, std): c = J(env); return c.kicking * ((c.kt <= KICK_HIT + .04) | (c.hitw > 0)) * torch.exp(-c.ferr / std ** 2)  # follow-through only pays after a hit
def heading_err(env): return J(env).steer()[:, None]   # the real robot gets this by adding up its gyro
def ball_front(env):  # full pay inside the band in front, fading over 4 cm outside it
    c = J(env); e = torch.clamp(c.p[:, :2].abs() - torch.tensor(BAND, device=env.device), min=0); return speed_ok(env) * (c.off <= 0) * torch.exp(-(e ** 2).sum(1) / .04 ** 2)
def ball_runs(env):  # the ball rolls faster than the dog, in front of the toes: only a real kick does that
    c = J(env); fast = (c.vball - c.vx) / .3; return torch.clamp(fast, 0, 1) * (c.p[:, 0] + SPOT > TOE) * (c.p[:, 1].abs() < .07) * (c.off <= 0)
def next_side(c): return -torch.where(c.armed != 0, c.armed, c.done)  # the foot whose turn it is: +1 left, -1 right
def in_lane(env, std):  # ball in front and in the lane of the foot whose turn it is
    c = J(env); x = c.p[:, 0] + SPOT; return speed_ok(env) * (c.off <= 0) * (x > TOE) * (x < .34) * torch.exp(-((c.p[:, 1] - LANE * next_side(c)) / std) ** 2)
def lopsided(env): return torch.clamp(J(env).asym[:, :8].abs().mean(1) / .2, 0, 2)  # legs on one side working differently from the other side, on average
def head_aside(env): return torch.clamp(J(env).asym[:, 8].abs() / .2, 0, 2)
def off_line(env): c = J(env); return torch.clamp((c.lat - c.lat0).abs() - .03, 0, .2) / .1
def head_still(env): return env.scene['robot'].data.body_link_ang_vel_w[:, env.scene['robot'].find_bodies('head_bottom_head_shell')[0][0]].pow(2).sum(1).clamp(max=60.)
def dabs(env): return J(env).dab  # touching the ball again and again instead of one clean kick
def straight(env, std): return torch.exp(-(J(env).steer() / std) ** 2)
def crab(env): return torch.clamp(J(env).vy.abs() / .05, 0, 3.)
def weave(env): c = J(env); return torch.clamp((c.lat - c.mid).abs() / .04, 0, 2)  # body off its own line (2 s average, so a push is not held against it): stops faking the zigzag with the body


def microdog_kick_env_cfg(play: bool = False):
    cfg = microdog_walk_env_cfg(play=play, recipe="air,lat")
    cfg.episode_length_s = 12.; cfg.scene.entities["ball"] = EntityCfg(spec_fn=ball_spec); cfg.sim.nconmax = 96; cfg.sim.njmax = 700
    cfg.sim.mujoco.cone = "pyramidal"; cfg.sim.mujoco.impratio = 1.  # as walking; elliptic took 9.6 s per iteration instead of 5.4
    cfg.scene.sensors = (*cfg.scene.sensors, ContactSensorCfg(name="ball_touch", primary=ContactMatch(mode="geom", pattern=("FL_foot_collision", "FR_foot_collision") + ("FL_leg_left_collision", "FR_leg_right_collision"), entity="robot"),
        secondary=ContactMatch(mode="body", pattern="ball", entity="ball"), fields=("found", "force"), reduce="maxforce", num_slots=1, history_length=4))
    tw = cfg.commands["twist"]; tw.rel_standing_envs = tw.rel_turn_in_place_envs = 0.; tw.resampling_time_range = (12., 12.)
    tw.ranges.lin_vel_x = SPEEDS[-1][1] if play else SPEEDS[0][1]; tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0., 0.); cfg.commands["head_pose"].zero_command_prob = 1.
    cfg.commands["ball"] = KickCfg(resampling_time_range=(1e9, 1e9))
    for g in ("actor", "critic"): cfg.observations[g].terms["ball"] = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "ball"})
    cfg.observations["actor"].terms["ball"].noise = Unoise(n_min=-.002, n_max=.002)
    ev = cfg.events
    if "push_robot" in ev: ev["push_robot"].params["velocity_range"] = {"x": (-.08, .08), "y": (-.08, .08)}
    ev["ball_floor"] = EventTermCfg(func=ball_floor, mode="startup")
    rw = cfg.rewards
    rw["track_linear_velocity"].weight = 2.; rw["track_linear_velocity"].params["std"] = .04; rw["track_angular_velocity"].weight = 1.; rw["track_lateral_velocity"].weight = .5
    rw["pose"].weight = .3; rw["look_tracking"].weight = .3; rw["air_time"].weight = .5; rw["upright"].weight = 1.; rw["action_rate_l2"].weight = -.05; rw["foot_slip"].weight = -.1; rw["self_collisions"].weight = -3.
    for k in ("foot_clearance", "foot_swing_height"): rw[k].weight *= .5
    rw["passes"] = RewardTermCfg(func=passes, weight=3.)
    rw["both_feet"] = RewardTermCfg(func=both_feet, weight=-3.); rw["idle_ball"] = RewardTermCfg(func=idle_ball, weight=-2., params={"after": .6}); rw["foot_resting"] = RewardTermCfg(func=foot_resting, weight=-1.); rw["ball_up"] = RewardTermCfg(func=ball_up, weight=-2.)
    rw["ball_lost"] = RewardTermCfg(func=lost_cost, weight=LOSS_COST[-1][2] if play else LOSS_COST[0][2]); rw["fell"] = RewardTermCfg(func=fell_cost, weight=-10.)
    rw["joint_speed_limit"] = RewardTermCfg(func=qh_mdp.joint_speed_over_limit, weight=-.5, params={"limit": .8 * 6.5 / .366, "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(FL|FR|RL|RR)_.*",))})
    rw["coat_touch"] = RewardTermCfg(func=qh_mdp.coat_touch, weight=-1.)
    for k in ("command_vel", "standing_envs", "look_range", "action_rate_weight"): cfg.curriculum.pop(k, None)
    if play: cfg.curriculum = {}
    else: cfg.curriculum["command_vel"] = CurriculumTermCfg(func=mdp.commands_vel, params={"command_name": "twist", "velocity_stages": [{"step": i * STEPS, "lin_vel_x": v, "lin_vel_y": (0., 0.), "ang_vel_z": (0., 0.)} for i, v in SPEEDS]})
    if not play: cfg.curriculum["loss_cost"] = CurriculumTermCfg(func=loss_cost_stage)
    # what the kicks add
    for g in ("actor", "critic"): cfg.observations[g].terms["heading_err"] = ObservationTermCfg(func=heading_err)
    cfg.observations["actor"].terms["heading_err"].noise = Unoise(n_min=-.03, n_max=.03); cfg.observations["actor"].terms["ball"].noise = Unoise(n_min=-.004, n_max=.004)
    rw.pop("track_lateral_velocity")  # that one only pays when a sideways speed is commanded: always 0 here
    rw["passes"].weight = 3.; rw["idle_ball"].params["after"] = 1.2; rw["idle_ball"].weight = -1.
    rw["ball_front"] = RewardTermCfg(func=ball_front, weight=1.5)
    rw["ball_runs"] = RewardTermCfg(func=ball_runs, weight=1.)
    rw["straight"] = RewardTermCfg(func=straight, weight=1.5, params={"std": .35}); rw["crab"] = RewardTermCfg(func=crab, weight=-1.5)
    rw["track_linear_velocity"].params["std"] = .06; rw["action_rate_l2"].weight = -.1; rw["look_tracking"].weight = 1.; rw["look_tracking"].params["std"] = .25; rw["dof_pos_limits"].weight *= 3
    rw["passes"].weight = 8.; rw["ball_front"].weight = 1.; rw["in_lane"] = RewardTermCfg(func=in_lane, weight=1.5, params={"std": .03}); rw["dabs"] = RewardTermCfg(func=dabs, weight=-4.); rw["idle_ball"].params["after"] = 2.; rw["ball_up"].weight = -.5
    rw["straight"].params["std"] = .15; rw["weave"] = RewardTermCfg(func=weave, weight=-1.); rw["track_linear_velocity"].weight = 3.; rw["track_linear_velocity"].params["std"] = .12
    rw["ball_runs"].weight = 1.5; rw["air_time"].weight = 0.; rw["pose"].weight = .15; rw["upright"].weight = .75; rw["upright"].params["std"] = math.sqrt(.15); rw["foot_slip"].weight = -.05; rw["action_rate_l2"].weight = -.05; rw["body_ang_vel"].weight = -.01; rw["angular_momentum"].weight = -.005  # loose body, as in the run recipe
    a = cfg.actions["joint_pos"]; a.scale = {**{k: v for k, v in a.scale.items() if "hip_yaw" not in k}, r"^(FL|FR)_hip_yaw$": .25, r"^(RL|RR)_hip_yaw$": 0.}
    for g in ("actor", "critic"): cfg.observations[g].terms["kick"] = ObservationTermCfg(func=kick_obs)
    rw["kick_form"] = RewardTermCfg(func=kick_form, weight=8., params={"std": .03}); rw["in_lane"].weight = .5
    rw["kick_aim"] = RewardTermCfg(func=kick_aim, weight=5.); rw["ball_runs"].weight = .3; rw["kick_form"].weight = 5.
    rw["idle_ball"].params["after"] = 3.5
    rw["off_line"] = RewardTermCfg(func=off_line, weight=-1.); rw["head_still"] = RewardTermCfg(func=head_still, weight=-.06)
    rw["self_collisions"].weight = -6.; rw["coat_touch"].weight = -3.; rw["look_tracking"].weight = 2.; rw["too_fast"] = RewardTermCfg(func=too_fast, weight=-1.); rw["lopsided"] = RewardTermCfg(func=lopsided, weight=-1.5); rw["head_aside"] = RewardTermCfg(func=head_aside, weight=-1.)
    if not play: cfg.curriculum["command_vel"].params["velocity_stages"] = [{"step": i * STEPS, "lin_vel_x": v, "lin_vel_y": (0., 0.), "ang_vel_z": (0., 0.)} for i, v in SPEEDS]
    return cfg


def microdog_kick_runner_cfg():
    rl = microdog_ppo_runner_cfg(); rl.experiment_name = "microdog_kick"; rl.max_iterations = 1500; rl.algorithm.entropy_coef = .003; rl.algorithm.learning_rate = 5e-4
    rl.algorithm = mirror.ppo_cfg(rl.algorithm, .5)  # left and right move the same way
    return rl
