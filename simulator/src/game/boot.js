// Loads the engines and one robot. The two WebAssembly engines are separate
// chunks, so the title is on screen before they arrive.
import mujocoWasm from "@mujoco/mujoco/mujoco.wasm?url";
import ortWasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { ARENA_WALL_H, ARENA_WALL_T } from "./constants.js";
import { loadSim } from "../core/sim.js";

const ROOT = "./robots";

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not load ${url} (${r.status})`);
  return r;
}

// Invisible physical walls where arena.js draws them.
const walls = (half) => (xml) => {
  const w = half + ARENA_WALL_T, h = ARENA_WALL_H / 2;
  const box = (x, y, sx, sy) => `<geom type="box" pos="${x} ${y} ${h}" size="${sx} ${sy} ${h}" friction="0.3"/>`;
  return xml.replace("</worldbody>", box(w, 0, ARENA_WALL_T, w) + box(-w, 0, ARENA_WALL_T, w) + box(0, w, w, ARENA_WALL_T) + box(0, -w, w, ARENA_WALL_T) + "</worldbody>");
};

let engines = null;
async function loadEngines(report) {
  report("Loading the physics engine", 0.1);
  const { default: loadMujoco } = await import("@mujoco/mujoco");
  const mujoco = await loadMujoco({ locateFile: () => mujocoWasm });
  report("Loading the policy runner", 0.4);
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: ortWasm };
  ort.env.logLevel = "error";
  return { mujoco, ort };
}

// Which robot to start with, and the other bodies it can switch to (such as skates).
export async function pickRobot() {
  const list = await (await get(`${ROOT}/index.json`)).json();
  const wanted = new URLSearchParams(location.search).get("robot");
  const id = list.robots.includes(wanted) ? wanted : list.default;
  return { id, modes: list.modes?.[id] ?? {} };
}

export async function loadRobot(id, half, report = () => {}) {
  const robot = await (await get(`${ROOT}/${id}/robot.json`)).json();
  report("Starting", 0.05, robot);
  engines ??= await loadEngines(report);
  const fetchFile = async (f) => {
    const url = `${ROOT}/${id}/${f}`;
    if (!__PACKED__ || !/\.(onnx|glb)$/.test(f)) return new Uint8Array(await (await get(url)).arrayBuffer());
    return Uint8Array.from(atob((await (await get(`${url}.json`)).json()).base64), (c) => c.charCodeAt(0));
  };
  report(`Building ${robot.name}`, 0.75);
  const [sim, body] = await Promise.all([loadSim({ ...engines, robot, fetchFile, sceneEdit: walls(half) }), fetchFile(robot.body)]);
  return { sim, robot, body: body.buffer };
}
