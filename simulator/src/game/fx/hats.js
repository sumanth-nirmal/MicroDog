// Dress-up: hats that sit on the robot's head. Pictures only; the physics does
// not feel them. robot.json says where the head is: show.hat {from, down, forward}.
import * as THREE from "three";
import { duckling } from "../ducklings.js";

const mat = (color) => new THREE.MeshStandardMaterial({ color, roughness: 0.5 });
const mesh = (geo, m, y = 0) => {
  const o = new THREE.Mesh(geo, m);
  o.position.y = y;
  o.castShadow = true;
  return o;
};
const group = (...parts) => { const g = new THREE.Group(); parts.forEach((p) => g.add(p)); return g; };

// Each hat stands on y = 0 and faces +x, in metres.
const MAKE = {
  duckling: () => {
    const d = duckling();
    d.ring.visible = false;
    d.body.position.y = -0.002;
    return d.g;
  },
  party: () => {
    const cone = group(mesh(new THREE.ConeGeometry(0.02, 0.052, 32), mat(0xff3fae), 0.026));
    [[0.012, 0.0145], [0.026, 0.0092], [0.038, 0.0047]].forEach(([y, r], i) => {
      const band = mesh(new THREE.TorusGeometry(r + 0.0008, 0.0016, 8, 32), mat([0xffe14d, 0x2fe0d0, 0xffe14d][i]), y);
      band.rotation.x = Math.PI / 2;
      cone.add(band);
    });
    cone.add(mesh(new THREE.SphereGeometry(0.0065, 16, 12), mat(0xffffff), 0.054));
    return cone;
  },
  propeller: () => {
    const cap = group(), dome = [0xff7a2f, 0x2f6fe0, 0xffd21f, 0x2fe0d0, 0xff3fae, 0x2f6fe0];
    dome.forEach((c, i) => cap.add(mesh(new THREE.SphereGeometry(0.023, 12, 12, (i * Math.PI) / 3, Math.PI / 3, 0, Math.PI / 2), mat(c))));
    cap.add(mesh(new THREE.CylinderGeometry(0.0013, 0.0013, 0.014, 8), mat(0x0d0b12), 0.029));
    const blades = group();
    for (const s of [-1, 1]) {
      const b = mesh(new THREE.SphereGeometry(1, 16, 10), mat(s > 0 ? 0xff3b30 : 0xffd21f));
      b.scale.set(0.014, 0.0012, 0.0045);
      b.position.x = 0.014 * s;
      blades.add(b);
    }
    blades.position.y = 0.036;
    cap.add(blades);
    cap.userData.spin = blades;
    return cap;
  },
  crown: () => {
    const gold = new THREE.MeshStandardMaterial({ color: 0xffc93c, roughness: 0.25, metalness: 0.6, side: THREE.DoubleSide });
    const crown = group(mesh(new THREE.CylinderGeometry(0.021, 0.019, 0.012, 40, 1, true), gold, 0.006));
    for (let i = 0; i < 7; i++) {
      const a = (i / 7) * 2 * Math.PI, x = 0.0205 * Math.cos(a), z = 0.0205 * Math.sin(a);
      const spike = mesh(new THREE.ConeGeometry(0.0062, 0.015, 4), gold, 0.0185), gem = mesh(new THREE.SphereGeometry(0.0028, 10, 8), mat(i % 2 ? 0xff3fae : 0x2fe0d0), 0.027);
      spike.position.x = gem.position.x = x;
      spike.position.z = gem.position.z = z;
      crown.add(spike, gem);
    }
    return crown;
  },
};
export const HATS = ["none", "duckling", "party", "propeller", "crown"];

export class Wardrobe {
  constructor(head, { from, down, forward }) {
    // Find the top of the head, whatever its shape; the copies are in the head's own frame.
    const f = new THREE.Vector3(...forward), d = new THREE.Vector3(...down), ray = new THREE.Raycaster(new THREE.Vector3(...from), d);
    const top = ray.intersectObjects(head.children.map((m) => new THREE.Mesh(m.geometry, m.material)), false)[0]?.point ?? new THREE.Vector3(...from);
    const up = d.clone().negate();
    this.place = new THREE.Group();
    this.place.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(f, up, f.clone().cross(up)));
    this.place.position.copy(top);
    head.add(this.place);
    this.hats = {};
  }
  wear(name) {
    for (const h of Object.values(this.hats)) h.visible = false;
    this.on = MAKE[name] ? (this.hats[name] ??= MAKE[name]()) : null;
    if (!this.on) return;
    this.place.add(this.on);
    this.on.visible = true;
    this.bounce = 1;
  }
  update(dt, speed) {
    if (!this.on) return;
    this.bounce = Math.max(0, this.bounce - 2.5 * dt); // lands with a little squash
    const k = 0.25 * Math.sin(this.bounce * 9) * this.bounce;
    this.on.scale.set(1 + k, 1 - k, 1 + k);
    if (this.on.userData.spin) this.on.userData.spin.rotation.y += (2 + 28 * speed) * dt;
  }
}
