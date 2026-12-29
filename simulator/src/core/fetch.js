// Fetch: walk to the toy, line up, pick it up, carry it, put it down.
// A direct port of MicroDog's training-side state machine (training/microdog/fetch.py),
// constants included. It only chooses which policy runs and what it is asked
// to do; the policies do all the moving.
import { clamp, wrap } from "./sim.js";

export const STATES = ["walk to sock", "line up", "stop", "pick up", "got it", "carry", "stop", "put down", "step back", "done", "gave up", "try again"];
export const [GO, ALIGN, STOP, PICK, READY, CARRY, HALT, PLACE, BACK, DONE, FAIL, RETRY] = STATES.keys();
const LIFTED = 0.025, HOLD = 0.02, STOP_S = 0.8;
const rot = ([x, y], a) => [Math.cos(a) * x - Math.sin(a) * y, Math.sin(a) * x + Math.cos(a) * y];
const hyp = Math.hypot;

export class Fetch {
  constructor(sim) {
    this.sim = sim;
    this.cfg = sim.robot.fetch;
    this.toy = sim.robot.toy;
    this.mouthIdx = sim.robot.joints.indexOf(sim.robot.mouth.joint);
    this.pads = this.cfg.padSites.map(sim.site);
    this.pick = sim.policies[this.cfg.policy];
    this.walk = sim.policies[sim.robot.drive.policy];
    this.headIdx = this.cfg.carry.map((n) => sim.robot.policies[sim.robot.drive.policy].outputs.indexOf(n));
  }

  start(goal) {
    Object.assign(this, { goal, state: GO, clk: 0, tries: 0, stops: 0, okc: 0, settle: 0, lost: 0, err: null, dropped: false });
  }

  get over() {
    return this.state === DONE || this.state === FAIL;
  }

  go(s) {
    this.state = s;
    this.clk = 0;
    this.okc = 0;
  }

  // Aim at the straightest stretch of the toy: a dropped or kicked sock is bent.
  toyPose(p = this.sim.toyPoints()) {
    const { legSegments: L, spacing } = this.toy;
    const len = hyp(p[L - 1][0] - p[0][0], p[L - 1][1] - p[0][1]) / ((L - 1) * spacing);
    if (len > 0.97) {
      const m = p.slice(0, L).reduce((s, a) => [s[0] + a[0] / L, s[1] + a[1] / L], [0, 0]);
      return [m[0], m[1], Math.atan2(p[L - 1][1] - p[0][1], p[L - 1][0] - p[0][0])];
    }
    let best = -1, bi = 0;
    for (let i = 0; i + 2 < p.length; i++) {
      const s = hyp(p[i + 2][0] - p[i][0], p[i + 2][1] - p[i][1]) - 0.004 * Math.abs(i + 1 - (L - 1) / 2);
      if (s > best) { best = s; bi = i; }
    }
    return [p[bi + 1][0], p[bi + 1][1], Math.atan2(p[bi + 2][1] - p[bi][1], p[bi + 2][0] - p[bi][0])];
  }

  held(p = this.sim.toyPoints()) {
    const [a, b] = this.pads.map((i) => this.sim.sitePos(i));
    const m = a.map((v, i) => (v + b[i]) / 2);
    let d = Infinity, z = 0, low = Infinity;
    for (const s of p) {
      const e = hyp(s[0] - m[0], s[1] - m[1], s[2] - m[2]);
      if (e < d) { d = e; z = s[2]; }
      low = Math.min(low, s[2]);
    }
    return d < HOLD && z > LIFTED && low > this.toy.radius + 0.004;
  }

  phase() {
    if (this.state === PICK || this.state === PLACE) return clamp(this.clk / this.cfg.period, 0, 1.25);
    return this.state === READY || this.state === CARRY || this.state === HALT ? 1 : 0;
  }

  mouth(phi) {
    const { closed, open } = this.sim.robot.mouth, u = (x) => clamp(x, 0, 1);
    const o = this.state === PLACE ? u((phi - 0.3) / 0.06) * (1 - u((phi - 0.85) / 0.1)) : u((phi - 0.02) / 0.08) * (1 - u((phi - 0.34) / 0.06));
    return closed + o * (open - closed);
  }

  drive(pos, yaw, tgt, finalYaw) {
    const e = [tgt[0] - pos[0], tgt[1] - pos[1]], d = hyp(...e), far = d > 0.25;
    const he = wrap((far ? Math.atan2(e[1], e[0]) : finalYaw) - yaw), eb = rot(e, -yaw);
    return {
      cmd: [far ? 0.4 * Math.max(Math.cos(he), 0) ** 2 : clamp(1.5 * eb[0], -0.25, 0.3), far ? 0 : clamp(1.5 * eb[1], -0.2, 0.2), clamp(2 * he, -1, 1)],
      d, he: wrap(finalYaw - yaw),
    };
  }

  // Decide this control step's velocity command and move between states.
  decide() {
    const { sim, cfg } = this, dt = sim.dt, p = sim.pose(), pos = [p.x, p.y], yaw = p.yaw;
    const pts = sim.toyPoints(), [sx, sy, sa] = this.toyPose(pts), held = this.held(pts), sg = [sx, sy];
    let cmd = [0, 0, 0];
    const near = this.state === ALIGN || this.state === STOP;
    const face = near || this.state === GO ? (this.face = wrap(sa - Math.PI / 2)) : this.face ?? wrap(sa - Math.PI / 2);
    const hv = [Math.cos(face), Math.sin(face)], back = cfg.reach - 0.003;
    const spot = [sg[0] - back * hv[0], sg[1] - back * hv[1]];

    // Walk to a point behind the pick spot, around the sock and never over it.
    if (this.state === GO) {
      const rel = rot([pos[0] - sg[0], pos[1] - sg[1]], -face), side = rel[1] >= 0 ? 1 : -1;
      const beside = rel[0] > -0.2 && Math.abs(rel[1]) < 0.32, past = rel[0] > -0.2 && !beside, detour = beside || past;
      const loc = rot(beside ? [clamp(rel[0], -0.1, 0.3), side * 0.42] : [-0.35, side * 0.42], face);
      const tgt = detour ? [sg[0] + loc[0], sg[1] + loc[1]] : [spot[0] - 0.15 * hv[0], spot[1] - 0.15 * hv[1]];
      const r = this.drive(pos, yaw, tgt, face);
      cmd = r.cmd;
      if (!detour && r.d < 0.05 && Math.abs(r.he) < 0.25) this.go(ALIGN);
    }

    const e = rot([spot[0] - pos[0], spot[1] - pos[1]], -yaw), er = [e[0], e[1], wrap(face - yaw)];
    this.err = near && this.err ? this.err.map((v, i) => 0.9 * clamp(v, -1, 1) + 0.1 * er[i]) : er;
    const [ex, ey, ew] = this.err;
    // The walking policy ignores very small commands, so line up in firm little steps.
    if (this.state === ALIGN) {
      const d = hyp(ex, ey), v = clamp(2 * d, 0.1, 0.15) / Math.max(d, 1e-4);
      cmd = [d > 0.008 ? ex * v : 0, d > 0.008 ? ey * v : 0, Math.abs(ew) > 0.08 ? Math.sign(ew) * clamp(1.5 * Math.abs(ew), 0.35, 0.6) : 0];
      this.okc = Math.abs(ex) < 0.008 && Math.abs(ey) < 0.008 && Math.abs(ew) < 0.12 ? this.okc + dt : 0;
      if (this.okc > 0.01) this.go(STOP);
    }
    if (this.state === STOP && this.clk > STOP_S) {
      this.stops++;
      const lx = clamp(0.001 * (this.stops - 4), 0, 0.004);
      if (Math.abs(ex) < 0.008 + lx && Math.abs(ey) < 0.01 + lx && Math.abs(ew) < 0.2) { this.go(PICK); this.tries++; }
      else this.go(ALIGN);
    }
    if (this.state === PICK && this.clk >= cfg.period) {
      this.stops = 0;
      this.go(held ? READY : this.tries < 3 ? RETRY : FAIL);
    }
    if (this.state === RETRY) { cmd = [-0.25, 0, 0]; if (this.clk > 1.5) this.go(GO); }
    if (this.state === READY && this.clk > 0.6) this.go(CARRY);

    // Stop so that the beak comes down on the goal.
    const g = [this.goal[0] - pos[0], this.goal[1] - pos[1]], dg = hyp(...g), hb = wrap(Math.atan2(g[1], g[0]) - yaw), gap = dg - cfg.landing;
    if (this.state === CARRY) {
      const k = Math.min(this.clk, 1);
      cmd = [k * (Math.abs(hb) < 0.6 ? Math.sign(gap) * clamp(1.5 * Math.abs(gap), 0.1, 0.35) : 0.1), 0, k * (Math.abs(hb) > 0.08 ? Math.sign(hb) * clamp(1.5 * Math.abs(hb), 0.35, 0.7) : 0)];
      this.lost = held ? 0 : this.lost + 1;
      if (this.lost > 10) { this.dropped = true; this.lost = 0; this.go(this.tries < 3 ? RETRY : FAIL); }
    }
    if (this.state === CARRY && Math.abs(gap) < 0.02 && Math.abs(hb) < 0.15) this.go(HALT);
    if (this.state === HALT && this.clk > 1) this.go(PLACE);
    if (this.state === PLACE && this.clk >= 1.05 * cfg.period) this.go(BACK);
    if (this.state === BACK) { cmd = [-0.3, 0, 0]; if (this.clk > 1.5) this.go(DONE); }
    return cmd;
  }

  // One control step.
  async step() {
    const { sim } = this, s = sim.state, cmd = this.decide();
    const bow = this.state === PICK || this.state === READY || this.state === PLACE, pol = bow ? this.pick : this.walk;
    const phi = this.phase(), c = 2 * Math.PI * Math.min(phi, 1);
    s.phase.set([Math.cos(c), Math.sin(c), phi / 1.25]);
    s.look.fill(0);
    let a = await pol.act(s); // sees the previous step's command, as in training
    const squaring = this.state === PICK && this.settle < this.cfg.squareUp;
    if (squaring) a.fill(0);
    if (!bow) for (const i of this.headIdx) a[i] = 0; // head still while walking: the sock stays in the beak
    s.twist.set(cmd);
    sim.target[this.mouthIdx] = this.mouth(phi);
    sim.advance(pol, a);
    if (!squaring) this.clk += sim.dt;
    this.settle = this.state === PICK ? this.settle + sim.dt : 0;
    if (sim.fallen()) this.go(FAIL);
  }
}
