// Little pictures and words that float up from the robot: hearts, Zzz, confetti, speech.
import * as THREE from "three";

const cache = new Map();
function texture(key, size, draw) {
  if (!cache.has(key)) {
    const c = document.createElement("canvas");
    [c.width, c.height] = size;
    draw(c.getContext("2d"), ...size);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    cache.set(key, t);
  }
  return cache.get(key);
}
const heart = (color) => texture(`heart${color}`, [64, 64], (g) => {
  g.fillStyle = color;
  g.strokeStyle = "#0d0b12";
  g.lineWidth = 5;
  g.lineJoin = "round";
  g.beginPath();
  g.moveTo(32, 56);
  g.bezierCurveTo(-8, 28, 12, 0, 32, 18);
  g.bezierCurveTo(52, 0, 72, 28, 32, 56);
  g.closePath();
  g.stroke();
  g.fill();
});
const word = (text, fill) => texture(`word${text}${fill}`, [512, 160], (g, w, h) => {
  g.font = "96px Anton, Impact, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.lineJoin = "round";
  g.lineWidth = 22;
  g.strokeStyle = "#0d0b12";
  g.strokeText(text, w / 2, h / 2);
  g.fillStyle = fill;
  g.fillText(text, w / 2, h / 2);
});
const square = (color) => texture(`sq${color}`, [8, 8], (g) => { g.fillStyle = color; g.fillRect(0, 0, 8, 8); });

export class Pops {
  constructor(scene) {
    this.scene = scene;
    this.list = [];
  }
  #add(map, at, { w, h = w, vel, life, gravity = 0, spin = 0, sway = 0, grow = 0 }) {
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false, depthTest: false, toneMapped: false }));
    s.position.copy(at);
    s.scale.set(w, h, 1);
    s.renderOrder = 20;
    this.scene.add(s);
    this.list.push({ s, w, h, vel, life, t: 0, gravity, spin, sway, grow, phase: Math.random() * 6 });
  }
  hearts(at, n = 5) {
    const p = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      p.copy(at).add({ x: 0.1 * (Math.random() - 0.5), y: 0.04 * Math.random(), z: 0.1 * (Math.random() - 0.5) });
      this.#add(heart(i % 2 ? "#ff5fa2" : "#ff7a2f"), p, { w: 0.022 + 0.014 * Math.random(), vel: new THREE.Vector3(0, 0.09 + 0.06 * Math.random(), 0), life: 1.1 + 0.5 * Math.random(), sway: 0.03 });
    }
  }
  say(at, text, fill = "#fff6e0", w = 0.16) {
    this.#add(word(text, fill), at, { w, h: w * 0.3125, vel: new THREE.Vector3(0, 0.05, 0), life: 1.2, grow: 1 });
  }
  zzz(at) {
    this.#add(word("Z", "#a9dbe8"), at, { w: 0.09, h: 0.028, vel: new THREE.Vector3(0.02, 0.05, 0), life: 2, sway: 0.02, grow: 0.5 });
  }
  confetti(at, n = 40) {
    const colors = ["#ff7a2f", "#2fe0d0", "#ff3fae", "#ffe14d", "#ffffff"];
    for (let i = 0; i < n; i++) {
      const a = Math.random() * 6.28, r = 0.15 + 0.3 * Math.random();
      this.#add(square(colors[i % 5]), at, { w: 0.008 + 0.006 * Math.random(), vel: new THREE.Vector3(r * Math.cos(a), 0.6 + 0.5 * Math.random(), r * Math.sin(a)), life: 1.5, gravity: 1.4, spin: 8 * (Math.random() - 0.5) });
    }
  }
  update(dt) {
    this.list = this.list.filter((p) => {
      p.t += dt;
      if (p.t >= p.life) {
        this.scene.remove(p.s);
        p.s.material.dispose();
        return false;
      }
      p.vel.y -= p.gravity * dt;
      p.s.position.addScaledVector(p.vel, dt);
      p.s.position.x += p.sway * Math.cos(5 * p.t + p.phase) * dt;
      p.s.position.y = Math.max(p.s.position.y, 0.004);
      p.s.material.rotation += p.spin * dt;
      const k = Math.min(1, p.t / 0.12) * (1 + (p.grow * p.t) / p.life / 2);
      p.s.scale.set(p.w * k, p.h * k, 1);
      p.s.material.opacity = Math.min(1, (3 * (p.life - p.t)) / p.life);
      return true;
    });
  }
}
