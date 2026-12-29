// The visible robot: body.glb holds meshes named "<body>:<colour>", with
// coordinates in that body's frame. This groups them per body and follows the
// physics. Works for any robot exported by tools/export_robot.py.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

export async function loadRig(sim, bytes) {
  const { scene } = await new GLTFLoader().parseAsync(bytes, "");
  const group = new THREE.Group(), bodies = new Map(), mats = new Map();
  const meshes = [], v = new THREE.Vector3();
  scene.updateMatrixWorld(true);
  scene.traverse((o) => o.isMesh && meshes.push(o));
  for (const o of meshes) {
    // GLTFLoader strips ":" from node names, so take the name from userData when it keeps it.
    const full = o.userData.name ?? o.name, body = full.slice(0, -6).replace(/[:_]$/, ""), hex = full.slice(-6);
    if (!bodies.has(body)) {
      const g = new THREE.Group();
      g.matrixAutoUpdate = false;
      bodies.set(body, { id: sim.id("body", (sim.robot.prefix ?? "") + body), g });
      group.add(g);
    }
    if (!mats.has(hex)) mats.set(hex, new THREE.MeshStandardMaterial({ color: `#${hex}`, roughness: 0.55, metalness: 0.02 }));
    // The file stores compact integers plus a node transform; unpack to plain metres.
    const src = o.geometry.getAttribute("position"), pos = new Float32Array(3 * src.count);
    for (let i = 0; i < src.count; i++) v.fromBufferAttribute(src, i).applyMatrix4(o.matrixWorld).toArray(pos, 3 * i);
    const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(pos, 3)).setIndex(o.geometry.index);
    const m = new THREE.Mesh(toCreasedNormals(geo, 0.6), mats.get(hex));
    m.castShadow = true;
    m.receiveShadow = true;
    bodies.get(body).g.add(m);
  }
  return { group, bodies: [...bodies.values()] };
}

// Physics runs at 50 Hz and the screen usually faster: keep the last two
// poses of every body and draw in between.
export class Poses {
  constructor(nbody) {
    this.a = { p: new Float64Array(3 * nbody), q: new Float64Array(4 * nbody) };
    this.b = { p: new Float64Array(3 * nbody), q: new Float64Array(4 * nbody) };
    this.v = new THREE.Vector3();
    this.q = new THREE.Quaternion();
    this.q2 = new THREE.Quaternion();
    this.one = new THREE.Vector3(1, 1, 1);
  }
  push(data) {
    [this.a, this.b] = [this.b, this.a];
    this.b.p.set(data.xpos);
    this.b.q.set(data.xquat);
  }
  snap(data) {
    this.push(data);
    this.push(data);
  }
  // World position and rotation of body i, k = 0..1 between the last two steps.
  at(i, k) {
    const { a, b } = this, l = (o) => a.p[3 * i + o] + k * (b.p[3 * i + o] - a.p[3 * i + o]), q = 4 * i;
    this.v.set(l(0), l(1), l(2));
    this.q.set(a.q[q + 1], a.q[q + 2], a.q[q + 3], a.q[q]).slerp(this.q2.set(b.q[q + 1], b.q[q + 2], b.q[q + 3], b.q[q]), k);
    return this;
  }
  apply(obj, i, k) {
    this.at(i, k);
    obj.matrix.compose(this.v, this.q, this.one);
    obj.matrixWorldNeedsUpdate = true;
  }
}
