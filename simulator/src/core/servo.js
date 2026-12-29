// Servo model: BAM "m6" (Better Actuator Models, Rhoban, Apache-2.0,
// https://github.com/Rhoban/bam), written for MuJoCo's WebAssembly build.
// A position servo as it really behaves: a firmware P loop sets a duty cycle,
// the battery sags, a current limiter cuts in, back-EMF eats torque at speed,
// and gearbox friction grows with load. Training used the same model, so the
// policies meet the servos they know.

const FRICTION_DOF = 1; // mjCNSTR_FRICTION_DOF
const KEYS = [
  "kt", "R", "friction_base", "friction_stribeck", "friction_viscous", "dtheta_stribeck", "alpha",
  "load_friction_motor", "load_friction_external", "load_friction_motor_stribeck",
  "load_friction_external_stribeck", "load_friction_motor_quad", "load_friction_external_quad",
];
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

export class Servos {
  constructor(cfg, names, qadr, vadr) {
    this.cfg = cfg;
    this.qadr = qadr;
    this.vadr = vadr;
    this.p = names.map((n) => {
      const use = cfg.use.find(([re]) => new RegExp(re).test(n));
      if (!use) throw new Error(`No servo type for joint "${n}"`);
      const t = cfg.types[use[1]];
      for (const k of KEYS) if (typeof t[k] !== "number") throw new Error(`Servo "${use[1]}" is missing "${k}"`);
      return t;
    });
    this.lag = cfg.commandDelaySteps;
    this.n = names.length;
    this.prev = new Float64Array(this.n);
    this.friction = null;
    this.queue = [];
  }

  reset() {
    this.prev.fill(0);
    this.queue.length = 0;
  }

  // Before every physics step: targets (rad) -> motor torque in ctrl, friction in the model.
  apply(model, data, target) {
    this.queue.push(Float64Array.from(target));
    if (this.queue.length > this.lag + 1) this.queue.shift();
    const cmd = this.queue[0];

    // Force of our own friction constraints on each joint, taken out of the external load below.
    const nv = model.nv;
    const fric = (this.friction ??= new Float64Array(nv)).fill(0);
    const nefc = data.nefc;
    if (nefc) {
      const type = data.efc_type, id = data.efc_id, force = data.efc_force;
      for (let i = 0; i < nefc; i++) if (type[i] === FRICTION_DOF) fric[id[i]] += force[i];
    }

    const { kp, errorGain, supply } = this.cfg;
    let load = 0;
    for (let j = 0; j < this.n; j++) load += Math.abs(this.prev[j]);
    const vin = Math.max(supply.volts - supply.dropPerNm * load, supply.minVolts);

    const q = data.qpos, dq = data.qvel, bias = data.qfrc_bias, con = data.qfrc_constraint, act = data.qfrc_actuator;
    const ctrl = data.ctrl, floss = model.dof_frictionloss, damp = model.dof_damping;
    for (let j = 0; j < this.n; j++) {
      const p = this.p[j], v = this.vadr[j], w = dq[v], emf = p.kt * w;
      let duty = (cmd[j] - q[this.qadr[j]]) * kp * errorGain;
      if (p.phaseCurrentLimit) {
        const span = (p.R * p.phaseCurrentLimit) / vin;
        duty = clamp(duty, emf / vin - span, emf / vin + span);
      } else if (p.supplyCurrentLimit) {
        const s = Math.sqrt(emf * emf + 4 * vin * p.R * p.supplyCurrentLimit);
        duty = clamp(duty, (emf - s) / (2 * vin), (emf + s) / (2 * vin));
      }
      duty = clamp(duty, -1, 1);
      const tau = (p.kt * (vin * duty - emf)) / p.R;

      const ext = -bias[v] + con[v] - fric[v], mot = act[v];
      const sb = Math.exp(-Math.pow(Math.abs(w) / p.dtheta_stribeck, p.alpha));
      const aE = Math.abs(ext), aM = Math.abs(mot);
      const quad = aM > aE ? p.load_friction_external_quad * aE * aE : p.load_friction_motor_quad * aM * aM;
      floss[v] = p.friction_base + sb * p.friction_stribeck
        + Math.abs(ext * p.load_friction_external - mot * p.load_friction_motor)
        + sb * Math.abs(ext * p.load_friction_external_stribeck - mot * p.load_friction_motor_stribeck)
        + sb * quad;
      damp[v] = p.friction_viscous;
      ctrl[j] = tau;
      this.prev[j] = tau;
    }
  }
}
