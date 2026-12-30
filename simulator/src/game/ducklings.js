// Rubber ducklings wait around the arena. Touch one and it falls in line
// behind the robot, which is, after all, sure that it is a duck. They are
// pictures only: the physics does not know about them.
import * as THREE from "three";

const GAP = 0.105, FIRST = 0.27, STEP = 0.015, REACH = 0.24, NOTICE = 2, WADDLE = 0.5; // m, m, m/s: a duckling that notices the robot comes running
let parts = null;
export function duckling() {
  parts ??= {
    yellow: new THREE.MeshStandardMaterial({ color: 0xffd21f, roughness: 0.35 }),
    orange: new THREE.MeshStandardMaterial({ color: 0xff7a2f, roughness: 0.4 }),
    black: new THREE.MeshStandardMaterial({ color: 0x0d0b12, roughness: 0.2 }),
    ball: new THREE.SphereGeometry(1, 20, 14),
    ring: new THREE.RingGeometry(0.045, 0.052, 40),
    glow: new THREE.MeshBasicMaterial({ color: 0xffd21f, transparent: true, opacity: 0.8, depthWrite: false }),
  };
  const g = new THREE.Group(), body = new THREE.Group();
  const add = (mat, sx, sy, sz, x, y, z) => {
    const m = new THREE.Mesh(parts.ball, parts[mat]);
    m.scale.set(sx, sy, sz);
    m.position.set(x, y, z);
    m.castShadow = true;
    body.add(m);
    return m;
  };
  add("yellow", 0.029, 0.019, 0.022, 0, 0.018, 0);
  add("yellow", 0.011, 0.008, 0.01, -0.027, 0.028, 0).rotation.z = -0.6; // tail
  add("yellow", 0.0165, 0.0165, 0.0165, 0.014, 0.047, 0); // head
  add("orange", 0.0095, 0.0032, 0.008, 0.031, 0.044, 0); // beak
  for (const s of [-1, 1]) {
    add("black", 0.0026, 0.0032, 0.002, 0.0255, 0.0515, s * 0.0095);
    add("yellow", 0.015, 0.009, 0.004, -0.004, 0.021, s * 0.021); // wing
  }
  const ring = new THREE.Mesh(parts.ring, parts.glow);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.002;
  g.add(body, ring);
  return { g, body, ring, x: 0, y: 0, yaw: 0, order: -1, t: Math.random() * 6 };
}

export class Ducklings {
  constructor(count, half) {
    this.half = half;
    this.notice = Math.min(NOTICE, half * 0.29); // they hide further away than this, so none comes before you go looking
    this.group = new THREE.Group();
    this.list = Array.from({ length: count }, duckling);
    for (const d of this.list) this.group.add(d.g);
    this.path = [];
    this.scatter();
  }
  get total() { return this.list.length; }
  // The closest duckling still hiding: where it is and how far.
  nearest(x, y) {
    let best = null;
    for (const d of this.list) {
      const e = Math.hypot(d.x - x, d.y - y);
      if (d.order < 0 && !(e >= best?.far)) best = { x: d.x, y: d.y, far: e };
    }
    return best;
  }
  get found() { return this.list.filter((d) => d.order >= 0).length; }

  scatter(avoid = { x: 0, y: 0 }) {
    const L = this.half - 0.45, clear = this.notice + 0.2, gap = this.half * 0.35;
    this.list.forEach((d, i) => {
      for (let k = 0; k < 200; k++) {
        d.x = L * (2 * Math.random() - 1);
        d.y = L * (2 * Math.random() - 1);
        if (Math.hypot(d.x - avoid.x, d.y - avoid.y) > clear && Math.hypot(d.x, d.y) > 0.45 && this.list.slice(0, i).every((o) => Math.hypot(o.x - d.x, o.y - d.y) > gap)) break;
      }
      d.yaw = Math.random() * 6.28;
      d.order = -1;
      d.ring.visible = true;
    });
    this.path = [];
  }

  // Robot at (x, y) heading yaw, MuJoCo coordinates. Returns how many joined just now.
  update(dt, { x, y, yaw }) {
    const p = this.path, last = p[0];
    if (!last) for (let i = 0; i < 200; i++) p.push([x - i * STEP * Math.cos(yaw), y - i * STEP * Math.sin(yaw)]);
    else {
      const d = Math.hypot(x - last[0], y - last[1]), n = Math.floor(d / STEP);
      for (let i = 1; i <= Math.min(n, 60); i++) p.unshift([last[0] + ((x - last[0]) * i) / n, last[1] + ((y - last[1]) * i) / n]);
      p.length = Math.min(p.length, 200 + Math.ceil((GAP * this.total) / STEP));
    }
    let joined = 0, order = this.found;
    for (const d of this.list) {
      d.t += dt;
      if (d.order < 0) {
        if (Math.hypot(d.x - x, d.y - y) < REACH) { d.order = order++; d.ring.visible = false; joined++; }
        const ex = x - d.x, ey = y - d.y, e = Math.hypot(ex, ey), keen = e < this.notice;
        if (keen) {
          d.x += (ex / e) * WADDLE * dt;
          d.y += (ey / e) * WADDLE * dt;
          d.yaw = Math.atan2(ey, ex);
        } else d.yaw += 0.6 * dt;
        d.body.position.y = keen ? 0.014 * Math.abs(Math.sin(11 * d.t)) : 0.004 + 0.004 * Math.sin(3 * d.t);
        d.body.rotation.x = keen ? 0.2 * Math.sin(11 * d.t) : 0;
      } else {
        const at = p[Math.min(p.length - 1, Math.round((FIRST + d.order * GAP) / STEP))], ex = at[0] - d.x, ey = at[1] - d.y, e = Math.hypot(ex, ey), v = Math.min(1, 9 * dt);
        d.x += ex * v; d.y += ey * v;
        const speed = (e * v) / Math.max(dt, 1e-3);
        if (speed > 0.03) { const w = Math.atan2(ey, ex); d.yaw += Math.atan2(Math.sin(w - d.yaw), Math.cos(w - d.yaw)) * Math.min(1, 10 * dt); }
        const go = Math.min(1, speed / 0.15);
        d.body.position.y = go * 0.014 * Math.abs(Math.sin(11 * d.t));
        d.body.rotation.x = go * 0.2 * Math.sin(11 * d.t);
      }
      d.g.position.set(d.x, 0, -d.y);
      d.g.rotation.y = d.yaw;
    }
    return joined;
  }
}
