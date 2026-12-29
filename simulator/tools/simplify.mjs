// Shrinks body_full.glb for the web: fewer triangles (never more than MAX_MM
// away from the original surface) and compact numbers.
// Usage: node tools/simplify.mjs in.glb out.glb [max error in mm, default 0.35]
import fs from "node:fs";
import { NodeIO } from "@gltf-transform/core";
import { KHRONOS_EXTENSIONS } from "@gltf-transform/extensions";
import { prune, quantize } from "@gltf-transform/functions";
import { MeshoptSimplifier as S } from "meshoptimizer";

const [src, dst, mm = "0.35"] = process.argv.slice(2);
await S.ready;
const io = new NodeIO().registerExtensions(KHRONOS_EXTENSIONS), doc = await io.read(src);
let before = 0, after = 0;
for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
  const pos = prim.getAttribute("POSITION"), p = new Float32Array(pos.getArray()), idx = new Uint32Array(prim.getIndices().getArray());
  // Small parts such as wheels need a finer limit than body shells to stay round.
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < p.length; k++) { lo[k % 3] = Math.min(lo[k % 3], p[k]); hi[k % 3] = Math.max(hi[k % 3], p[k]); }
  const size = Math.max(...hi.map((h, k) => h - lo[k])), limit = Math.min(Number(mm) / 1000, Math.max(0.0001, 0.006 * size));
  const [i] = S.simplify(idx, p, 3, 0, limit, ["ErrorAbsolute", "Prune"]);
  if (!i.length) throw new Error(`${mesh.getName()} vanished`);
  const [map, n] = S.compactMesh(i), v = new Float32Array(3 * n);
  map.forEach((to, from) => { if (to !== 0xffffffff) v.set(p.subarray(3 * from, 3 * from + 3), 3 * to); });
  before += idx.length / 3; after += i.length / 3;
  // New accessors, not setArray: identical parts (left and right wheels) share theirs.
  prim.setAttribute("POSITION", doc.createAccessor().setType("VEC3").setBuffer(pos.getBuffer()).setArray(v));
  prim.setIndices(doc.createAccessor().setType("SCALAR").setBuffer(pos.getBuffer()).setArray(n < 65536 ? Uint16Array.from(i) : i));
}
await doc.transform(prune(), quantize({ quantizePosition: 14 }));
await io.write(dst, doc);
console.log(`${Math.round(before)} -> ${Math.round(after)} triangles, ${(fs.statSync(dst).size / 1e6).toFixed(1)} MB`);
