// The picture of the Micro Duck ball: orange, with bands so you can see it roll.
import * as THREE from "three";

export function makeBall(radius) {
  const g = new THREE.Group(), geo = new THREE.SphereGeometry(radius, 40, 28), pos = geo.getAttribute("position"), col = new Float32Array(3 * pos.count);
  const orange = new THREE.Color(0xff8c1a), cream = new THREE.Color(0xfaf8f2);
  for (let i = 0; i < pos.count; i++) (Math.abs(pos.getX(i)) < 0.17 * radius || Math.abs(pos.getZ(i)) < 0.17 * radius ? cream : orange).toArray(col, 3 * i);
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45 }));
  m.castShadow = m.receiveShadow = true;
  g.add(m);
  g.matrixAutoUpdate = false;
  g.visible = false;
  return g;
}
