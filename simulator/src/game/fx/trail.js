// A glowing stripe on the floor behind each skate.
import * as THREE from "three";

const N = 140, WIDTH = 0.007, EVERY = 0.02;
export function makeTrail(color) {
  const pos = new Float32Array(N * 6), alpha = new Float32Array(N * 2), idx = [], pts = [];
  for (let i = 0; i < N; i++) {
    alpha[2 * i] = alpha[2 * i + 1] = (1 - i / (N - 1)) ** 1.5;
    if (i) idx.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1);
  }
  const geo = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(pos, 3)).setAttribute("alpha", new THREE.BufferAttribute(alpha, 1)).setIndex(idx);
  const mesh = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: { c: { value: new THREE.Color(color) } },
    vertexShader: "attribute float alpha; varying float a; void main(){ a = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: "uniform vec3 c; varying float a; void main(){ gl_FragColor = vec4(c, .8 * a); }",
  }));
  mesh.frustumCulled = false;
  return {
    mesh,
    clear() { pts.length = 0; },
    update(x, z) { // three.js floor coordinates
      if (!pts.length || Math.hypot(x - pts[0][0], z - pts[0][1]) > EVERY) { pts.unshift([x, z]); if (pts.length > N) pts.pop(); }
      for (let i = 0; i < N; i++) {
        const p = i ? pts[Math.min(i, pts.length - 1)] : [x, z], q = pts[Math.min(i + 1, pts.length - 1)], dx = p[0] - q[0], dz = p[1] - q[1], l = Math.hypot(dx, dz) || 1, k = (WIDTH / 2 / l) * (l === 1 && !dx ? 0 : 1);
        pos.set([p[0] - dz * k, 0.003, p[1] + dx * k, p[0] + dz * k, 0.003, p[1] - dx * k], 6 * i);
      }
      geo.attributes.position.needsUpdate = true;
    },
  };
}
