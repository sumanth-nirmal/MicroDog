// What the robot does when it is not fetching: drive (walk, run or skate),
// one-shot moves with a trained policy, scripted poses it holds, and small
// head and beak gestures on top. Which of these exist comes from robot.json.
import { clamp } from "./sim.js";

const SETTLE = 0.5; // s of standing still before a move starts
const BLEND = 15; // control steps to slide into a scripted pose
const ease = (u) => 0.5 - 0.5 * Math.cos(Math.PI * clamp(u, 0, 1));
const slew = (from, to, d) => from + clamp(to - from, -d, d);
const bump = (t, T, r = 0.2) => Math.min(ease(t / r), ease((T - t) / r));

// Gestures: seconds -> radians added to the head joints, and how far the beak is open (0..1).
export const GESTURES = {
  speak: { seconds: 0.75, at: (t) => ({ neck_pitch: 0.12 * bump(t, 0.75), head_pitch: -0.2 * bump(t, 0.75), mouth: Math.max(0, Math.sin((2 * Math.PI * t) / 0.36)) }) },
  tilt: { seconds: 1.7, at: (t) => ({ head_roll: 0.3 * bump(t, 1.7, 0.3), neck_pitch: 0.12 * bump(t, 1.7, 0.3) }) },
  tiltBack: { seconds: 1.7, at: (t) => ({ head_roll: -0.3 * bump(t, 1.7, 0.3), neck_pitch: 0.12 * bump(t, 1.7, 0.3) }) },
  nuzzle: { seconds: 1.8, at: (t) => ({ head_roll: 0.24 * Math.sin(9 * t) * bump(t, 1.8), head_pitch: -0.25 * bump(t, 1.8), mouth: 0.35 * bump(t, 1.8) }) },
};

// Metres to the wall straight ahead, in an arena with walls `half` metres from the middle.
function wallAhead(p, half) {
  const c = Math.cos(p.yaw), s = Math.sin(p.yaw);
  return Math.min(c ? (half - Math.sign(c) * p.x) / Math.abs(c) : Infinity, s ? (half - Math.sign(s) * p.y) / Math.abs(s) : Infinity);
}

// Keeps a player from ramming a wall `half` metres from the middle: slow down, stop,
// and on skates, which cannot go backwards, steer back towards the middle.
export function mindTheWalls(p, half, cmd, run, drive) {
  let [v, y, w] = cmd;
  if (v <= 0) return { cmd, run };
  const ahead = wallAhead(p, half);
  if (drive.minForward) {
    if (ahead < 3.1) {
      const e = Math.atan2(-p.y, -p.x) - p.yaw;
      w = (Math.sin(e) >= 0 ? 1 : -1) * drive.turn;
    }
  } else {
    if (ahead < 1.25) run = false;
    if (ahead < 0.3) v = 0;
  }
  return { cmd: [v, y, w], run };
}

// Zoomies: the robot runs up and down the arena with nobody steering. It dashes until a wall is
// near, slows down, turns towards the middle and dashes again. `turning` is the last answer's.
export function zoomies(p, half, drive, turning = 0) {
  const e = Math.atan2(-p.y, -p.x) - p.yaw, home = Math.atan2(Math.sin(e), Math.cos(e));
  if (turning ? Math.abs(home) < 0.4 : wallAhead(p, half) > 2.1) turning = 0;
  else turning ||= home >= 0 ? 1 : -1;
  return { cmd: [turning ? 0.25 : drive.forward, 0, turning * drive.turn], run: !turning, turning };
}

// A stroll with nobody steering: towards `goal` if there is one, otherwise in a wide curve, and
// back towards the middle when a wall is near.
export function stroll(p, half, drive, goal) {
  if (wallAhead(p, half) < 0.8) goal = { x: 0, y: 0 };
  let w = 0.35 * drive.turn;
  if (goal) {
    const e = Math.atan2(goal.y - p.y, goal.x - p.x) - p.yaw;
    w = clamp(1.5 * Math.atan2(Math.sin(e), Math.cos(e)), -drive.turn, drive.turn);
  }
  return { cmd: [drive.forward, 0, w], run: false };
}

export class Brain {
  constructor(sim) {
    const { drive, mouth, joints } = sim.robot;
    this.sim = sim;
    this.walk = sim.policies[drive.policy];
    this.sprint = drive.run && sim.policies[drive.run.policy];
    this.mouth = mouth && { ...mouth, i: joints.indexOf(mouth.joint) };
    this.lookNames = Object.keys(drive.look ?? {});
    this.lookIdx = this.lookNames.map((n) => joints.indexOf(n));
    this.reset();
  }

  reset() {
    Object.assign(this, { twist: [0, 0], move: null, queued: null, still: 0, gesture: null, look: [0, 0, 0, 0], fast: false });
  }

  can(name) {
    return !!this.sim.clips[name];
  }

  // "sit", "bow"...; asking for the pose it is holding makes it stand up again.
  play(name) {
    if (!this.can(name)) return false;
    if (this.move?.name === name) this.stand();
    else {
      this.stand();
      this.queued = name;
    }
    return true;
  }

  stand() {
    this.queued = null;
    if (this.move) this.move.leaving = true;
  }

  gestureNow(name) {
    this.gesture = { ...GESTURES[name], name, t: 0 };
  }

  get doing() {
    return this.move?.name ?? this.queued ?? null;
  }

  // cmd: [forward, left, turn]; look: 4 head offsets the robot should aim for.
  async step(cmd, { run = false, look } = {}) {
    const { sim } = this, { drive } = sim.robot, dt = sim.dt;
    const busy = this.move || this.queued;
    if (busy && (cmd[0] || cmd[2])) this.stand();
    const go = !this.move && !this.queued;

    // Speed changes gradually, so gaits can take over from each other.
    const fast = go && run && this.sprint && cmd[0] > 0;
    let v = go ? (fast ? drive.run.forward : cmd[0]) : 0, w = go ? cmd[2] : 0;
    if (go && drive.minForward && (v > 0 || w)) v = Math.max(v, drive.minForward);
    // Skates: ease off for a turn, and steer gently until there is enough speed to lean on.
    if (drive.slowTurn && this.twist[0] < drive.slowTurn[0]) w = clamp(w, -drive.slowTurn[1], drive.slowTurn[1]);
    if (drive.turnForward) v = Math.min(v, drive.forward + (drive.turnForward - drive.forward) * Math.min(1, Math.abs(w) / drive.turn));
    if (this.fast) w = clamp(w, -drive.run.turn, drive.run.turn);
    const top = drive.forward;
    // Out of a run it slows down gently: braking harder can tip it over.
    this.twist[0] = slew(this.twist[0], v, (fast ? 1.2 : this.twist[0] > top ? 0.7 : 3) * dt);
    this.twist[1] = slew(this.twist[1], w, 5 * dt);
    if (this.sprint) this.fast = fast ? this.fast || this.twist[0] > top - 0.05 : this.fast && this.twist[0] > top + 0.005;
    this.still = Math.abs(this.twist[0]) + Math.abs(this.twist[1]) < 0.02 ? this.still + dt : 0;

    const extra = this.#head(look, dt);
    if (this.queued && !this.move && this.still > SETTLE) {
      const name = this.queued, m = sim.robot.moves[name];
      this.move = { name, ...m, clip: sim.clips[name], f: 0, k: 0, from: Array.from(sim.target), leaving: false };
      this.queued = null;
      if (m.policy) {
        sim.setClip(this.move.clip, 0);
        sim.handOver(sim.policies[m.policy]);
      }
    }
    if (this.move) return this.#play(extra);

    const p = this.fast ? this.sprint : this.walk, s = sim.state;
    s.twist.set([this.twist[0], 0, this.twist[1]]);
    s.look.set(this.fast ? [0, 0, 0, 0] : this.look);
    s.phase.set([1, 0, 0]);
    sim.handOver(p);
    const a = await p.act(s);
    sim.advance(p, a, extra);
  }

  async #play(extra) {
    const m = this.move, { sim } = this, last = m.clip.joints.length - 1;
    if (m.policy) {
      const p = sim.policies[m.policy];
      sim.setClip(m.clip, m.f);
      const a = await p.act(sim.state);
      sim.advance(p, a, extra);
      if (++m.f > last) this.#done();
      return;
    }
    const q = m.clip.joints[m.f], u = ease(++m.k / BLEND);
    for (let i = 0; i < q.length; i++) sim.target[i] = m.from[i] + u * (q[i] - m.from[i]);
    this.lookIdx.forEach((i, k) => (sim.target[i] += u * this.look[k]));
    sim.physics(extra);
    if (m.leaving) {
      if (--m.f < 0) this.#done();
    } else m.f = Math.min(m.f + 1, last);
  }

  #done() {
    this.move = null;
    this.still = 0;
  }

  // Smooth the look direction and add the running gesture. Returns [[joint, radians], ...].
  #head(look = [0, 0, 0, 0], dt) {
    for (let i = 0; i < 4; i++) this.look[i] += 0.08 * (look[i] - this.look[i]);
    const g = this.gesture, out = [];
    let open = 0;
    if (g) {
      const o = g.at((g.t += dt));
      open = o.mouth ?? 0;
      this.lookNames.forEach((n, k) => o[n] && out.push([this.lookIdx[k], o[n]]));
      if (g.t >= g.seconds) this.gesture = null;
    }
    if (this.mouth) this.sim.target[this.mouth.i] = this.mouth.closed;
    if (this.mouth && open) out.push([this.mouth.i, open * (this.mouth.open - this.mouth.closed)]);
    return out;
  }
}
