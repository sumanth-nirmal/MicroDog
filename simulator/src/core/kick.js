// Ball kicking: the bookkeeping around the trained kicking policy. A direct
// port of the training task (training/microdog/tasks/kick.py),
// constants included. It measures where the ball is, says whose turn it is and
// when the foot should meet the ball, and hands that to the policy as inputs.
// The policy moves every joint; nothing here touches the robot or the ball.
import { clamp, wrap } from "./sim.js";

const SPOT = 0.23; // m ahead of the torso where the ball should be on average
const TOE = 0.113, HIT = 0.131; // m ahead: a touch counts as a kick beyond this; toe meets ball here
const GAP = 0.6; // s between two kicks
const T_HIT = 0.24, T_END = 0.5, T_REST = 0.25; // s: toe meets ball, kick over, shortest pause
const LANE = 0.035; // m, sideways line of each front foot
const OUT = 0.018, TOUCH_N = 0.02;
const LOST = { near: 0.1, far: 0.6, side: 0.16 }; // m, as in training

const ROOM = 2.3, WALL = 0.45; // m to the wall ahead: start curving, give up
const TURN = 0.3; // rad/s, the fastest its line may turn while it keeps the ball

export const [AIM, READY, KICK, OVER] = [0, 1, 2, 3];

export class Kick {
  constructor(sim) {
    const { mj, robot } = sim, c = robot.kick, type = mj.mjtObj.mjOBJ_SENSOR;
    this.sim = sim;
    this.cfg = c;
    this.policy = sim.policies[c.policy];
    // Force between the ball and each front leg: the strongest of the physics steps in one control step.
    sim.watch = [c.touch.left, c.touch.right].map((names) => names.map((n) => {
      const i = mj.mj_name2id(sim.model, type?.value ?? type, n);
      if (i < 0) throw new Error(`${robot.scene} has no sensor called "${n}"`);
      return sim.model.sensor_adr[i];
    }));
    sim.touch = [0, 0];
    this.state = OVER;
    this.kicks = 0;
  }

  // ---- the game side: find room, start, keep away from the walls, stop

  // `side`: the foot that kicks first, +1 left, -1 right.
  start(side = Math.random() < 0.5 ? 1 : -1) {
    this.side = side;
    this.state = AIM;
    this.kicks = 0;
  }

  // Hand the robot back to the walking policy. The ball stays where it is and rolls on.
  stop() {
    this.state = OVER;
    this.physicsLikeTraining(false);
  }

  get over() {
    return this.state === OVER;
  }

  // One control step. `brain` walks; `steer` (-1..1) is the player; `half` is the arena's half-size.
  async step(brain, steer = 0, half = Infinity) {
    const p = this.sim.pose(), c = Math.cos(p.yaw), s = Math.sin(p.yaw);
    const ahead = Math.min(c ? (half - Math.sign(c) * p.x) / Math.abs(c) : Infinity, s ? (half - Math.sign(s) * p.y) / Math.abs(s) : Infinity);
    const home = wrap(Math.atan2(-p.y, -p.x) - p.yaw);
    if (this.state === AIM || this.state === READY) {
      if (this.state === AIM && (ahead > half * 0.9 || Math.abs(home) < 0.2)) this.state = READY;
      await brain.step([0, 0, this.state === AIM ? Math.sign(home) * clamp(1.5 * Math.abs(home), 0.35, 1) : 0]);
      if (this.state === READY && brain.still > 0.4) this.drop(this.side);
      return;
    }
    if (ahead < ROOM) steer = Math.sign(home) || 1;
    if (steer) this.turn(clamp(steer, -1, 1) * TURN * this.sim.dt);
    await this.kickStep();
    if (this.lost || ahead < WALL || this.sim.fallen()) this.stop();
  }

  // Roll the ball out in front of one foot, as every training run began, and go after it.
  drop(side) {
    const p = this.sim.pose(), c = Math.cos(p.yaw), s = Math.sin(p.yaw), y = LANE * side;
    this.sim.placeBall(p.x + c * SPOT - s * y, p.y + s * SPOT + c * y, 0.1 * c, 0.1 * s);
    this.physicsLikeTraining(true);
    this.begin(-side);
    this.state = KICK;
  }

  // The sock grip needs MuJoCo's elliptic contacts; kicking was trained with the pyramidal ones.
  physicsLikeTraining(on) {
    const o = this.sim.model.opt;
    this.usual ??= [o.cone, o.impratio];
    [o.cone, o.impratio] = on ? [0, 1] : this.usual;
  }

  // ---- the training side

  // `lastKicker`: +1 left, -1 right; the other foot goes first.
  begin(lastKicker) {
    const p = this.sim.pose();
    Object.assign(this, { done: lastKicker, armed: 0, last: 0, tKick: 9, kt: 9, kside: 0, ky: 0, vx: 0, h0: p.yaw, kicks: 0, lost: false });
    this.lat0 = this.lateral(p);
    this.measure();
    this.z = 0;
    this.inputs();
  }

  lateral(p) {
    return -Math.sin(this.h0) * p.x + Math.cos(this.h0) * p.y;
  }

  // Change the line it runs along by `d` radians, from where it is now.
  turn(d) {
    this.h0 = wrap(this.h0 + d);
    this.lat0 = this.lateral(this.sim.pose());
  }

  get next() {
    return -(this.armed || this.done);
  }

  // Ball and body as they are now. In training these are read just before the last
  // physics step of a control step (sim.onLastStep), and the heading after it.
  measure() {
    const p = this.sim.pose(), { qvel } = this.sim.data, r = this.sim.rootV, q = this.sim.ballQ, [x, y, z] = this.sim.data.qpos.slice(q, q + 3), b = this.sim.ballV;
    const c = Math.cos(p.yaw), s = Math.sin(p.yaw), rot = (a, b) => [c * a + s * b, c * b - s * a];
    [this.x, this.y] = rot(x - p.x, y - p.y);
    this.z = z - this.sim.robot.ball.radius;
    this.vel = rot(qvel[b] - qvel[r], qvel[b + 1] - qvel[r + 1]);
    this.vball = rot(qvel[b], qvel[b + 1])[0];
    this.vbody = rot(qvel[r], qvel[r + 1])[0];
    this.lat = this.lateral(p);
  }

  get steer() {
    return wrap(this.sim.pose().yaw - this.h0) + clamp(this.lat - this.lat0, -0.25, 0.25);
  }

  // After a control step: what happened, and when is the next kick?
  update(touch = this.sim.touch) {
    const dt = this.sim.dt;
    this.vx = 0.9 * this.vx + 0.1 * this.vbody;
    this.tKick += dt;
    this.kt += dt;
    const side = (touch[0] > TOUCH_N) - (touch[1] > TOUCH_N);
    if (side && this.x > TOE && this.tKick >= GAP) {
      this.armed = side;
      this.tKick = 0;
      this.kicks++;
    }
    const turn = this.y * this.next < -0.025 ? -this.next : this.next; // the foot on the ball's side
    const gap = this.x - HIT, close = this.vx - this.vball, ttc = gap / Math.max(close, 0.05);
    if (this.kt > T_END + T_REST && close > 0.05 && ttc < T_HIT && gap > 0.005) {
      this.kt = clamp(T_HIT - ttc, 0, T_HIT);
      this.kside = turn;
    }
    if (this.kt < T_HIT) this.ky = clamp(this.y * this.kside + OUT, 0.015, 0.065) * this.kside;
    if (side) this.last = side;
    this.lost = this.x < LOST.near || this.x > LOST.far || Math.abs(this.y) > LOST.side;
  }

  // What the policy may look at.
  inputs() {
    const s = this.sim.state, on = this.kt < T_END ? 1 : 0, a = 2 * Math.PI * clamp(this.kt / T_END, 0, 1);
    const steer = this.steer;
    s.twist.set([this.cfg.speed, 0, clamp(-1.5 * steer, -0.6, 0.6)]);
    s.look.fill(0);
    s.ball.set([this.x - SPOT, this.y, this.z, this.vel[0], this.vel[1], this.last > 0 ? 1 : 0, this.last < 0 ? 1 : 0]);
    s.headingError[0] = steer;
    s.kick.set([on * this.kside, on * Math.sin(a), on * Math.cos(a), this.next, on * this.ky * 10]);
  }

  // One control step of the policy.
  async kickStep() {
    const { sim, policy } = this;
    sim.handOver(policy);
    const a = await policy.act(sim.state);
    sim.onLastStep = () => this.measure();
    sim.advance(policy, a);
    sim.onLastStep = null;
    this.update();
    this.inputs();
  }
}
