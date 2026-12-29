// Loads the simulator in Node, exactly the code the page runs.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import loadMujoco from "@mujoco/mujoco";
import * as ort from "onnxruntime-web/wasm";
import { loadSim } from "../src/core/sim.js";

const ROBOTS = path.join(path.dirname(fileURLToPath(import.meta.url)), "../public/robots");
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";
let mujoco;

// `half`: also put the arena walls in, that many metres from the middle.
export async function nodeSim(id = "microdog", half) {
  mujoco ??= await loadMujoco();
  const dir = path.join(ROBOTS, id), robot = JSON.parse(fs.readFileSync(path.join(dir, "robot.json"), "utf8"));
  const w = half + 0.05, box = (x, y, sx, sy) => `<geom type="box" pos="${x} ${y} .125" size="${sx} ${sy} .125" friction="0.3"/>`;
  const sceneEdit = half && ((xml) => xml.replace("</worldbody>", box(w, 0, 0.05, w) + box(-w, 0, 0.05, w) + box(0, w, w, 0.05) + box(0, -w, w, 0.05) + "</worldbody>"));
  return loadSim({ sceneEdit, mujoco, ort, robot, fetchFile: async (f) => fs.readFileSync(path.join(dir, f)) });
}

// Small seeded random numbers, so a failing run can be repeated.
export function rng(seed) {
  let a = seed >>> 0;
  return (lo = 0, hi = 1) => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return lo + ((t ^ (t >>> 14)) >>> 0) / 4294967296 * (hi - lo);
  };
}
