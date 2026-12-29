// A soft-looking sock wrapped around the physics chain (7 capsules: 4 for the
// leg, 3 for the foot). One tube whose rings follow the chain every frame.
import * as THREE from "three";

const RINGS = 56, SIDES = 20;
const STRIPES = [[0, "#f2f2ea"], [0.13, "#f2732a"], [0.2, "#f2f2ea"], [0.25, "#f2732a"], [0.32, "#3b6fd9"], [0.9, "#f2f2ea"]];
const HEEL = [0.5, 0.62, "#f2f2ea"];

export function makeSock(ids) {
  const n = ids.length, geo = new THREE.BufferGeometry();
  const pos = new Float32Array((RINGS + 1) * (SIDES + 1) * 3), col = new Float32Array(pos.length), idx = [];
  const c = new THREE.Color();
  for (let r = 0; r <= RINGS; r++) {
    const t = r / RINGS;
    let hex = STRIPES[0][1];
    for (const [at, h] of STRIPES) if (t >= at) hex = h;
    if (t > HEEL[0] && t < HEEL[1]) hex = HEEL[2];
    c.set(hex);
    for (let s = 0; s <= SIDES; s++) {
      col.set([c.r, c.g, c.b], 3 * (r * (SIDES + 1) + s));
      if (r < RINGS && s < SIDES) {
        const a = r * (SIDES + 1) + s, b = a + SIDES + 1;
        idx.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
  }
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.setIndex(idx);
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, side: THREE.DoubleSide }));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;

  const P = ids.map(() => new THREE.Vector3()), S = ids.map(() => new THREE.Vector3()), U = ids.map(() => new THREE.Vector3());
  const curve = new THREE.CatmullRomCurve3(P, false, "centripetal");
  const p = new THREE.Vector3(), side = new THREE.Vector3(), up = new THREE.Vector3(), v = new THREE.Vector3();
  const first = new THREE.Vector3(), last = new THREE.Vector3();
  function update(poses, k) {
    ids.forEach((id, i) => {
      poses.at(id, k);
      P[i].copy(poses.v);
      S[i].set(0, 1, 0).applyQuaternion(poses.q);
      U[i].set(0, 0, 1).applyQuaternion(poses.q);
    });
    // The cloth reaches a little past the first and last capsule.
    first.copy(P[0]).sub(P[1]).setLength(0.012);
    last.copy(P[n - 1]).sub(P[n - 2]).setLength(0.012);
    for (let r = 0; r <= RINGS; r++) {
      const t = r / RINGS, x = t * (n - 1), i = Math.min(Math.floor(x), n - 2), f = x - i;
      curve.getPoint(t, p);
      if (r < 3) p.addScaledVector(first, 1 - r / 3);
      if (r > RINGS - 3) p.addScaledVector(last, 1 - (RINGS - r) / 3);
      side.copy(S[i]).lerp(S[i + 1], f).normalize();
      up.copy(U[i]).lerp(U[i + 1], f).normalize();
      const toe = Math.sqrt(Math.max(0, 1 - ((t - 0.86) / 0.14) ** 2 * (t > 0.86 ? 1 : 0)));
      // Looks only: a wide open cuff with ribs, a round heel and a fuller foot. The physics is the capsule chain.
      const heel = Math.exp(-(((t - 0.55) / 0.09) ** 2)), cuff = Math.max(0, 1 - t / 0.16), tip = t > 0.86;
      const w = (0.0165 + 0.0045 * heel + 0.0035 * cuff + (t > 0.62 ? 0.002 : 0)) * (tip ? 0.15 + 0.85 * toe : 1);
      const h = (0.0098 + 0.0022 * heel + 0.003 * cuff) * (tip ? 0.2 + 0.8 * toe : 1);
      for (let s = 0; s <= SIDES; s++) {
        const a = (s / SIDES) * 2 * Math.PI, rib = t < 0.16 && s % 2 ? 0.93 : 1;
        v.copy(p).addScaledVector(side, rib * w * Math.cos(a)).addScaledVector(up, rib * h * Math.sin(a));
        v.toArray(pos, 3 * (r * (SIDES + 1) + s));
      }
    }
    geo.attributes.position.needsUpdate = true;
    geo.computeVertexNormals();
  }
  return { mesh, update };
}
