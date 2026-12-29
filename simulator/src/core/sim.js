// The robot-agnostic simulator: MuJoCo physics + servo model + policies.
// No three.js and no DOM in here, so the same code runs in the page and in
// the Node tests.
import { Servos } from "./servo.js";
import { Policy } from "./policy.js";

export const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
export const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

// fetchFile(name) -> ArrayBuffer | Uint8Array for a file next to robot.json.
export async function loadSim({ mujoco, ort, robot, fetchFile, sceneEdit }) {
  let xml = new TextDecoder().decode(await fetchFile(robot.scene));
  if (sceneEdit) xml = sceneEdit(xml);
  const model = mujoco.MjModel.from_xml_string(xml);
  const sessions = {};
  for (const [name, p] of Object.entries(robot.policies)) {
    sessions[name] = await ort.InferenceSession.create(new Uint8Array(await fetchFile(p.file)), { executionProviders: ["wasm"] });
  }
  const clips = {};
  for (const [name, m] of Object.entries(robot.moves ?? {})) clips[name] = JSON.parse(new TextDecoder().decode(await fetchFile(m.file)));
  return new Sim({ mujoco, ort, robot, model, sessions, clips });
}

export class Sim {
  constructor({ mujoco, ort, robot, model, sessions, clips = {} }) {
    this.clips = clips;
    this.mj = mujoco;
    this.robot = robot;
    this.model = model;
    this.data = new mujoco.MjData(model);
    const { mjOBJ_BODY, mjOBJ_JOINT, mjOBJ_SITE } = mujoco.mjtObj;
    const val = (e) => e?.value ?? e;
    this.id = (kind, name) => {
      const i = mujoco.mj_name2id(model, val({ body: mjOBJ_BODY, joint: mjOBJ_JOINT, site: mjOBJ_SITE }[kind]), name);
      if (i < 0) throw new Error(`${robot.scene} has no ${kind} called "${name}"`);
      return i;
    };
    const pre = robot.prefix ?? "";
    this.site = (n) => this.id("site", pre + n);
    this.root = this.id("body", pre + robot.root);
    this.rootQ = model.jnt_qposadr[model.body_jntadr[this.root]];
    this.rootV = model.jnt_dofadr[model.body_jntadr[this.root]];
    const j = robot.joints.map((n) => this.id("joint", pre + n));
    if (j.length !== model.nu) throw new Error(`robot.json lists ${j.length} joints but the scene has ${model.nu} motors`);
    this.qadr = j.map((i) => model.jnt_qposadr[i]);
    this.vadr = j.map((i) => model.jnt_dofadr[i]);
    this.home = robot.joints.map((n) => robot.pose[n]);
    this.servos = new Servos(robot.servos, robot.joints, this.qadr, this.vadr);
    this.policies = {};
    for (const [n, p] of Object.entries(robot.policies)) this.policies[n] = new Policy(n, p, sessions[n], robot.joints, robot.pose, ort);
    if (robot.freeJoints) {
      const { match, friction } = robot.freeJoints;
      for (let i = 0; i < model.njnt; i++) if (mujoco.mj_id2name(model, val(mjOBJ_JOINT), i).includes(match)) model.dof_frictionloss[model.jnt_dofadr[i]] = friction;
    }
    model.opt.timestep = robot.physics.timestep;
    // MuJoCo on the CPU needs more solver rounds than the GPU trainer's 10: with 10 the sock slides out of the beak.
    model.opt.iterations = robot.physics.iterations ?? 100;
    model.opt.ls_iterations = robot.physics.lsIterations ?? 50;
    this.decimation = robot.physics.decimation;
    this.dt = robot.physics.timestep * this.decimation;
    const n = robot.joints.length;
    this.target = Float64Array.from(this.home);
    // What the policies may look at. `phase` starts as "clock at zero".
    this.state = {
      gyro: new Float32Array(3), gravity: new Float32Array(3), jointPos: new Float32Array(n), jointVel: new Float32Array(n),
      jointVelPrev: new Float32Array(n), lastAction: new Float32Array(robot.policies[robot.drive.policy].outputs.length),
      twist: new Float32Array(3), look: new Float32Array(4), phase: Float32Array.of(1, 0, 0),
      clip: new Float32Array(3 * n + 6),
      ball: new Float32Array(7), headingError: new Float32Array(1), kick: new Float32Array(5),
    };
    if (robot.toy) {
      const t = robot.toy;
      this.toyBodies = t.segments.map((s) => this.id("body", t.prefix + s));
      const jt = model.body_jntadr[this.id("body", t.body)];
      this.toyQ = model.jnt_qposadr[jt];
      this.toyV = model.jnt_dofadr[jt];
      this.toyDofs = 6 + 2 * (t.segments.length - 1);
    }
    if (robot.ball) {
      this.ballId = this.id("body", robot.ball.body);
      const jb = model.body_jntadr[this.ballId];
      this.ballQ = model.jnt_qposadr[jb];
      this.ballV = model.jnt_dofadr[jb];
    }
    this.reset();
  }

  reset({ x = 0, y = 0, yaw = 0 } = {}) {
    const { data, model } = this;
    this.mj.mj_resetData(model, data);
    const q = data.qpos, r = this.rootQ;
    q[r] = x; q[r + 1] = y; q[r + 2] = this.robot.spawnHeight;
    q[r + 3] = Math.cos(yaw / 2); q[r + 4] = 0; q[r + 5] = 0; q[r + 6] = Math.sin(yaw / 2);
    this.qadr.forEach((a, i) => (q[a] = this.home[i]));
    this.servos.reset();
    this.running = undefined;
    this.base = this.home;
    this.target.set(this.home);
    for (const k of ["lastAction", "twist", "look"]) this.state[k].fill(0);
    this.state.phase.set([1, 0, 0]);
    if (this.toyBodies) this.placeToy(50, 50, 0);
    if (this.ballId) this.placeBall(60, 60); // out of the way
    this.mj.mj_forward(model, data);
    this.sense();
    this.state.jointVelPrev.set(this.state.jointVel);
  }

  // Put the toy flat on the floor with the middle of its leg part at (x, y), leg along `yaw`.
  placeToy(x, y, yaw, height = 0.0005) {
    const t = this.robot.toy, q = this.data.qpos, v = this.data.qvel, a = this.toyQ;
    const half = ((t.legSegments - 1) * t.spacing) / 2;
    q[a] = x - half * Math.cos(yaw); q[a + 1] = y - half * Math.sin(yaw); q[a + 2] = t.radius + height;
    q[a + 3] = Math.cos(yaw / 2); q[a + 4] = 0; q[a + 5] = 0; q[a + 6] = Math.sin(yaw / 2);
    for (let i = 0; i < this.toyDofs - 6; i++) q[a + 7 + i] = 0;
    for (let i = 0; i < this.toyDofs; i++) v[this.toyV + i] = 0;
    this.mj.mj_forward(this.model, this.data);
  }

  // Put the ball on the floor at (x, y), rolling at (vx, vy).
  placeBall(x, y, vx = 0, vy = 0) {
    const { qpos: q, qvel: v } = this.data, a = this.ballQ, b = this.ballV, r = this.robot.ball.radius;
    q[a] = x; q[a + 1] = y; q[a + 2] = r + 0.0005;
    q[a + 3] = 1; q[a + 4] = q[a + 5] = q[a + 6] = 0;
    v[b] = vx; v[b + 1] = vy; v[b + 2] = 0;
    v[b + 3] = -vy / r; v[b + 4] = vx / r; v[b + 5] = 0;
    this.mj.mj_forward(this.model, this.data);
  }

  toyPoints() {
    const x = this.data.xpos;
    return this.toyBodies.map((b) => [x[3 * b], x[3 * b + 1], x[3 * b + 2]]);
  }

  pose() {
    const q = this.data.qpos, r = this.rootQ, [w, x, y, z] = [q[r + 3], q[r + 4], q[r + 5], q[r + 6]];
    return { x: q[r], y: q[r + 1], z: q[r + 2], yaw: Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)), up: 1 - 2 * (x * x + y * y) };
  }

  sitePos(id) {
    const s = this.data.site_xpos;
    return [s[3 * id], s[3 * id + 1], s[3 * id + 2]];
  }

  sense() {
    const { state: s, data } = this, q = data.qpos, v = data.qvel, r = this.rootQ;
    const [w, x, y, z] = [q[r + 3], q[r + 4], q[r + 5], q[r + 6]];
    s.gyro.set([v[this.rootV + 3], v[this.rootV + 4], v[this.rootV + 5]]);
    s.gravity.set([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))]);
    s.jointVelPrev.set(s.jointVel);
    for (let i = 0; i < this.qadr.length; i++) {
      s.jointPos[i] = q[this.qadr[i]] - this.home[i];
      s.jointVel[i] = v[this.vadr[i]];
    }
  }

  // Point the "clip" input at frame `f` of a move: the pose now, 0.1 s and 0.3 s ahead, then tilt and speed.
  setClip(clip, f) {
    const c = this.state.clip, n = this.home.length, last = clip.joints.length - 1;
    [0, 5, 15].forEach((ahead, k) => {
      const q = clip.joints[Math.min(f + ahead, last)];
      for (let i = 0; i < n; i++) c[k * n + i] = q[i] - this.home[i];
    });
    c.set(clip.gravity[Math.min(f, last)], 3 * n);
    c.set(clip.motion[Math.min(f, last)], 3 * n + 3);
    this.base = clip.joints[Math.min(f, last)];
    this.clipUp = -clip.gravity[Math.min(f, last)][2];
  }

  // Hand over to another policy without a jolt.
  handOver(policy) {
    if (this.running === policy) return;
    if (this.running !== undefined) this.state.lastAction = policy.actionFor(this.target, this.base);
    else if (this.state.lastAction.length !== policy.idx.length) this.state.lastAction = new Float32Array(policy.idx.length);
    this.running = policy;
  }

  // One 50 Hz control step: action (network output) -> physics -> fresh sensor values.
  // `extra`: [[joint, radians], ...] added on top, for gestures.
  advance(policy, action, extra) {
    policy.toTargets(action, this.target, this.base);
    this.state.lastAction.set(action);
    this.physics(extra);
  }

  // The same step for a scripted pose: the servos chase `this.target`, no policy involved.
  physics(extra = []) {
    for (const [i, v] of extra) this.target[i] += v;
    if (this.watch) this.touch.fill(0);
    for (let k = 0; k < this.decimation; k++) {
      if (k === this.decimation - 1) this.onLastStep?.();
      this.servos.apply(this.model, this.data, this.target);
      this.mj.mj_step(this.model, this.data);
      if (!this.watch) continue;
      const f = this.data.sensordata;
      this.watch.forEach((adrs, i) => adrs.forEach((a) => (this.touch[i] = Math.max(this.touch[i], Math.hypot(f[a], f[a + 1], f[a + 2])))));
    }
    this.mj.mj_forward(this.model, this.data);
    this.sense();
    for (const [i, v] of extra) this.target[i] -= v;
  }

  // Tipped over, compared with how upright the body should be: a "real duck" stand tilts it on purpose.
  fallen() {
    return this.pose().up < (this.running?.follow ? this.clipUp : 1) - 0.6;
  }
}
