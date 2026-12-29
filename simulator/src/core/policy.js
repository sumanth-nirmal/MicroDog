// Policies described by data: which inputs a network wants, in which order,
// and how its outputs become joint targets. Everything robot-specific comes
// from robot.json, nothing from this file.

// Every input a settings file may name. Each writes its values into `out` at `i` and returns the next index.
export const INPUTS = {
  gyro: (s, out, i) => put(out, i, s.gyro),
  gravity: (s, out, i) => put(out, i, s.gravity),
  jointPos: (s, out, i) => put(out, i, s.jointPos), // relative to the default pose
  jointVel: (s, out, i) => put(out, i, s.jointVel),
  jointVelPrev: (s, out, i) => put(out, i, s.jointVelPrev), // one control step old, like the real bus
  lastAction: (s, out, i) => put(out, i, s.lastAction),
  twist: (s, out, i) => put(out, i, s.twist), // forward, left, turn-left
  look: (s, out, i) => put(out, i, s.look), // head command, 4 joints
  phase: (s, out, i) => put(out, i, s.phase), // cos, sin, clock of a one-shot move
  ball: (s, out, i) => put(out, i, s.ball), // where the ball is and how it moves, seen from the robot; which foot touched it last
  headingError: (s, out, i) => put(out, i, s.headingError), // how far off its line it runs
  kick: (s, out, i) => put(out, i, s.kick), // whose turn, and how far along the kick is
  clip: (s, out, i) => put(out, i, s.clip), // where a scripted move is now and is going next
};
function put(out, i, v) {
  out.set(v, i);
  return i + v.length;
}

export class Policy {
  constructor(name, cfg, session, joints, pose, ort) {
    this.name = name;
    this.session = session;
    this.ort = ort;
    this.inputs = cfg.inputs.map((k) => {
      if (!INPUTS[k]) throw new Error(`Policy "${name}" asks for an unknown input "${k}". Known: ${Object.keys(INPUTS).join(", ")}`);
      return INPUTS[k];
    });
    this.idx = cfg.outputs.map((j) => {
      const i = joints.indexOf(j);
      if (i < 0) throw new Error(`Policy "${name}" drives "${j}", which is not in "joints"`);
      return i;
    });
    this.scale = cfg.outputs.map((j) => (typeof cfg.scale === "number" ? cfg.scale : cfg.scale[j] ?? 1));
    this.offset = cfg.outputs.map((j) => (cfg.offset ?? pose)[j]);
    this.clamp = cfg.outputs.map((j) => cfg.clamp?.[j] ?? [-Infinity, Infinity]);
    this.follow = !!cfg.follow; // outputs are corrections on top of the move being played
    this.obs = null;
  }

  // The action that would hold `target`: what a policy that takes over should believe it did last.
  actionFor(target, base) {
    return Float32Array.from(this.idx, (j, k) => (this.scale[k] ? (target[j] - (this.follow ? base[j] : this.offset[k])) / this.scale[k] : 0));
  }

  observe(state) {
    const buf = (this.scratch ??= new Float32Array(512));
    let n = 0;
    for (const f of this.inputs) n = f(state, buf, n);
    return (this.obs = buf.slice(0, n));
  }

  async act(state) {
    const obs = this.observe(state);
    const out = await this.session.run({ [this.session.inputNames[0]]: new this.ort.Tensor("float32", obs, [1, obs.length]) });
    const a = Float32Array.from(out[this.session.outputNames[0]].data);
    if (a.length !== this.idx.length) throw new Error(`Policy "${this.name}" returned ${a.length} values, its settings list ${this.idx.length} joints`);
    return a;
  }

  // Network output -> joint targets (rad), written into the full target array.
  // `base` is the current frame of the move, for policies that follow one.
  toTargets(a, target, base) {
    for (let k = 0; k < this.idx.length; k++) {
      const from = this.follow ? base[this.idx[k]] : this.offset[k];
      target[this.idx[k]] = Math.min(Math.max(a[k] * this.scale[k] + from, this.clamp[k][0]), this.clamp[k][1]);
    }
  }
}
