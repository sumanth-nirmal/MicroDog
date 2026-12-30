// The game loop: input -> policies -> physics -> picture. Pollen's game.js was
// written around the Micro Duck; this one reads everything about the robot
// from its settings file and leaves skills to src/core.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { useGame, gameApi } from "../store.js";
import { ARENA_HALF, RINK_HALF } from "./constants.js";
import { makeInfiniteGrid, makeArenaWalls } from "./arena.js";
import { createWaypointMarker } from "./fx/waypoint-marker.js";
import { Controller } from "./controls/controller.js";
import { KeyboardSource } from "./controls/keyboard.js";
import { TouchSource } from "./controls/touch.js";
import { pickRobot, loadRobot } from "./boot.js";
import { loadRig, Poses } from "./rig.js";
import { makeSock } from "./sock.js";
import { makeBall } from "./ball.js";
import { makeTrail } from "./fx/trail.js";
import { Pops } from "./fx/pops.js";
import { HATS, Wardrobe } from "./fx/hats.js";
import { snap } from "./photo.js";
import { Ducklings } from "./ducklings.js";
import { sfx, unlock, unlockLater, setMuted, rolling } from "./fx/sound.js";
import { Fetch, STATES, DONE, PICK } from "../core/fetch.js";
import { Kick, KICK } from "../core/kick.js";
import { Brain, mindTheWalls, stroll, zoomies } from "../core/brain.js";
import { clamp, wrap } from "../core/sim.js";

const HOME = [0, 0]; // where the sock goes, MuJoCo coordinates
const SOCK_LIMIT = 1.5; // leave room to walk around the sock
const CLICK_PX = 8, CLICK_MS = 400;
const PET_REACH = 0.085; // m from the head or back
const NAP_AFTER = 40; // s without input
const BEST_KEY = "microdog-duck-dash", HAT_KEY = "microdog-hat";
const get = useGame.getState, set = (o) => useGame.setState(o);
const store = { // private windows may have none: things then last until the page closes
  read: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  write: (k, v) => { try { localStorage.setItem(k, String(v)); } catch { /* fine */ } },
};
const pick = (a) => a[Math.floor(Math.random() * a.length)];

// The laundry spot: a round mat on the floor.
function makeMat() {
  const g = new THREE.Group();
  const disc = (r0, r1, color, opacity, y) => {
    const m = new THREE.Mesh(r0 ? new THREE.RingGeometry(r0, r1, 64) : new THREE.CircleGeometry(r1, 64), new THREE.MeshStandardMaterial({ color, transparent: true, opacity, roughness: 1, polygonOffset: true, polygonOffsetFactor: -2 }));
    m.rotation.x = -Math.PI / 2;
    m.position.y = y;
    m.receiveShadow = true;
    m.renderOrder = 1;
    g.add(m);
  };
  disc(0, 0.17, 0x2f6fe0, 0.9, 0.0012);
  disc(0.135, 0.15, 0xfaf8f2, 0.95, 0.0016);
  g.position.set(HOME[0], 0, -HOME[1]);
  return g;
}

// A chevron on the floor beside the robot that points to the nearest hidden duckling.
function makePointer() {
  const s = new THREE.Shape([[0.062, 0], [-0.028, 0.048], [-0.008, 0], [-0.028, -0.048]].map((p) => new THREE.Vector2(...p)));
  const m = new THREE.Mesh(new THREE.ShapeGeometry(s), new THREE.MeshBasicMaterial({ color: 0xffd21f, transparent: true, depthWrite: false, toneMapped: false }));
  m.renderOrder = 10;
  return m;
}

// Everything that belongs to one body of the robot: on its feet, or on skates.
async function makeKit(id, { half, ducks, sockArena }, report) {
  const { sim, robot, body } = await loadRobot(id, half, report);
  const rig = await loadRig(sim, body), poses = new Poses(sim.model.nbody);
  const scene = new THREE.Group(), world = new THREE.Group(); // MuJoCo is z-up, three.js y-up
  world.rotation.x = -Math.PI / 2;
  world.add(rig.group);
  scene.add(world);
  const sock = robot.toy ? makeSock(sim.toyBodies) : null;
  if (sock) { world.add(sock.mesh); sock.mesh.visible = false; }
  const ball = robot.ball ? makeBall(robot.ball.radius) : null;
  if (ball) world.add(ball);
  if (sockArena) scene.add(makeMat());
  const { wallMats, wallMeshes } = makeArenaWalls(half);
  scene.add(...wallMeshes);
  const ducklings = new Ducklings(ducks, half);
  scene.add(ducklings.group);
  const show = robot.show ?? {}, pre = robot.prefix ?? "";
  const trails = (show.trail ?? []).map((b, i) => ({ id: sim.id("body", pre + b), ...makeTrail(i ? 0xff3fae : 0x2fe0d0) }));
  for (const t of trails) scene.add(t.mesh);
  const names = Object.keys(robot.drive.look ?? {});
  const headId = show.head ? sim.id("body", pre + show.head) : sim.root, headRig = rig.bodies.find((b) => b.id === headId);
  let pointer = null;
  if (robot.drive.minForward) world.add((pointer = makePointer()));
  return {
    pointer, wardrobe: show.hat && headRig ? new Wardrobe(headRig.g, show.hat) : null,
    id, sim, robot, rig, poses, scene, sock, ball, half, wallMats, ducklings, trails,
    brain: new Brain(sim),
    fetcher: robot.fetch && robot.toy ? new Fetch(sim) : null,
    kicker: robot.kick && robot.ball ? new Kick(sim) : null,
    head: headId,
    feet: (show.feet ?? []).map((f) => ({ id: sim.site(f), up: false })),
    lookAt: Object.fromEntries(names.map((n, i) => [n, i])),
  };
}

export async function bootGame({ scene, camera, renderer }) {
  let kit, modes;
  const kits = {};
  try {
    const { id, modes: m } = await pickRobot();
    modes = { walk: id, ...m };
    kit = kits.walk = await makeKit(id, { half: ARENA_HALF, ducks: 4, sockArena: true }, (step, progress, r) => set({ step, progress, ...(r && { robot: r }) }));
  } catch (e) {
    console.error(e);
    set({ boot: "error", step: e.message || String(e) });
    return;
  }

  // --- picture
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const grid = makeInfiniteGrid();
  grid.material.uniforms.uFadeDist.value = 4;
  scene.add(grid, kit.scene);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.ShadowMaterial({ opacity: 0.55 }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.receiveShadow = true;
  shadow.position.y = 0.0004;
  scene.add(shadow);
  const sun = new THREE.DirectionalLight(0xffffff, 1.7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.5, far: 4 });
  sun.shadow.normalBias = 0.002;
  scene.add(sun, sun.target);
  const marker = createWaypointMarker(), pops = new Pops(scene);
  scene.add(marker.group);

  const orbit = new OrbitControls(camera, renderer.domElement);
  Object.assign(orbit, { enableDamping: true, dampingFactor: 0.08, enablePan: false, minDistance: 0.35, maxDistance: 3.2, maxPolarAngle: 1.45, minPolarAngle: 0.25 });
  const portrait = () => innerHeight > innerWidth;
  const focus = new THREE.Vector3(0, 0.08, 0);
  camera.position.set(0.62, 0.42, 0.72).multiplyScalar(portrait() ? 1.55 : 1);
  orbit.target.copy(focus);

  // --- input
  const limits = () => { const d = kit.robot.drive; return [d.forward, d.backward, d.turn]; };
  const keyboard = new KeyboardSource({ getVelocityLimits: limits }), touch = new TouchSource({ getVelocityLimits: limits });
  const controller = new Controller({ sources: [keyboard, touch] });
  controller.init();
  controller.setLocked(true);

  let mode = "idle"; // "idle" | "drive" | "fetch" | "kick"
  let fellAt = 0, restAt = 0, praiseUntil = 0, time = 0, dropAt = null, wantFetch = false, hadRun = false, kicks = 0, turning = 0;
  let lastInput = 0, nextFidget = 6, nextZ = 0, cursor = null, cursorAt = -99, speed = 0, dashFrom = 0;
  const onMat = () => { const [x, y] = kit.fetcher.toyPose(); return Math.hypot(x - HOME[0], y - HOME[1]) < 0.2; };
  const headPos = (up = 0.07) => { kit.poses.at(kit.head, 1); return new THREE.Vector3(kit.poses.v.x, kit.poses.v.z + up, -kit.poses.v.y); };

  const say = (activity) => get().activity !== activity && set({ activity });
  const playing = () => get().playing && !get().switching;
  let auto = null; // { step, until }: the robot drives itself after a ?move= link, until somebody takes over
  const touched = () => { lastInput = time; auto = null; if (!get().used) set({ used: true }); };

  // The Run button. With a touch stick it only sets the pace; on a computer the dog also takes off by itself.
  function toggleRun() {
    if (get().run) return stopRun();
    if (mode === "fetch") return;
    endKick();
    putBallAway();
    kit.brain.stand();
    wantFetch = false;
    turning = 0;
    set({ run: true });
  }
  const stopRun = () => get().run && set({ run: false });

  function newDucks() {
    kit.ducklings.scatter(kit.sim.pose());
    dashFrom = 0;
    set({ ducks: 0, ducksTotal: kit.ducklings.total, dash: 0, dashDone: false });
  }
  // Kicking: the ball rolls out in front, the trained policy does the rest.
  function toggleKick() {
    if (!kit.kicker || fellAt || mode === "fetch") return;
    if (mode === "kick") return endKick();
    if (kit.brain.doing) kit.brain.stand();
    stopRun();
    wantFetch = false;
    kicks = 0;
    kit.kicker.start();
    mode = "kick";
    set({ kicking: true, kicks: 0 });
  }
  function endKick() {
    if (mode !== "kick") return;
    kit.kicker.stop();
    kit.brain.reset();
    mode = "idle";
    praiseUntil = time + 1.5;
    lastInput = time;
    set({ kicking: false });
  }
  // The ball would get in the way of a fetch.
  function putBallAway() {
    if (!kit.ball?.visible) return;
    kit.sim.placeBall(60, 60);
    kit.ball.visible = false;
  }
  function respawn(fresh) {
    endKick();
    stopRun();
    const { sim, sock, fetcher } = kit;
    const out = sock?.mesh.visible, p = out ? fetcher.toyPose() : null;
    sim.reset();
    kit.brain.reset();
    if (kit.ball) kit.ball.visible = false;
    if (out) sim.placeToy(clamp(p[0], -SOCK_LIMIT, SOCK_LIMIT), clamp(p[1], -SOCK_LIMIT, SOCK_LIMIT), p[2]);
    kit.poses.snap(sim.data);
    for (const t of kit.trails) t.clear();
    kit.ducklings.path = [];
    mode = "idle";
    fellAt = 0;
    wantFetch = false;
    marker.update(0, null);
    if (fresh) newDucks();
  }
  function startFetch() {
    if (!kit.fetcher || !kit.sock.mesh.visible) return;
    endKick();
    stopRun();
    putBallAway();
    wantFetch = true;
  }
  function throwSock(x, y) {
    if (!kit.sock || fellAt) return;
    touched();
    dropAt = [clamp(x, -SOCK_LIMIT, SOCK_LIMIT), clamp(y, -SOCK_LIMIT, SOCK_LIMIT)];
  }
  function throwAnywhere() {
    const p = kit.sim.pose();
    for (let i = 0; i < 40; i++) {
      const a = Math.random() * 2 * Math.PI, d = 0.55 + Math.random() * 0.85, x = d * Math.cos(a), y = d * Math.sin(a);
      if (Math.hypot(x - p.x, y - p.y) > 0.45) return throwSock(x, y);
    }
    throwSock(1, 0);
  }

  // One name for every button and key. Moves wait until the robot stands still.
  const SAY = ["QUOOF!", "WUACK!", "QUACK?", "WOOF?"];
  function speak() {
    kit.brain.gestureNow("speak");
    sfx.speak();
    pops.say(headPos(0.09), pick(SAY));
  }
  function act(name) {
    if (!playing() || fellAt) return;
    touched();
    if (name === "speak") speak();
    else if (name === "tilt") { kit.brain.gestureNow(pick(["tilt", "tiltBack"])); sfx.curious(); pops.say(headPos(0.09), "?", "#ffe14d", 0.12); }
    else if (kit.brain.can(name) && mode !== "fetch") { endKick(); stopRun(); kit.brain.play(name); }
  }
  function pet() {
    touched();
    if (mode === "kick" ? false : mode !== "fetch" || kit.fetcher.state < PICK) kit.brain.gestureNow("nuzzle");
    sfx.chirp();
    pops.hearts(headPos(0.03), 6);
    if (!get().petted) set({ petted: true });
  }
  // The crown is the prize for finding every duckling on skates.
  function wear(name) {
    kit.wardrobe?.wear(name);
    set({ hat: name });
    store.write(HAT_KEY, name);
  }
  function nextHat() {
    if (!kit.wardrobe || !playing()) return;
    touched();
    const own = HATS.filter((h) => h !== "crown" || get().best != null);
    wear(own[(own.indexOf(get().hat) + 1) % own.length]);
    sfx.pop();
    if (get().hat !== "none") kit.brain.gestureNow(pick(["tilt", "tiltBack"]));
  }
  function photo() {
    if (!playing()) return;
    touched();
    sfx.shutter();
    set({ photo: snap(renderer, scene, camera) });
  }
  const loads = {};
  const loadKit = (to) => (loads[to] ??= makeKit(modes[to], { half: RINK_HALF, ducks: 10 }).catch((e) => { delete loads[to]; throw e; }));
  async function switchMode(to = get().mode === "walk" ? "skates" : "walk") {
    if (!modes[to] || get().switching || to === get().mode) return;
    touched();
    set({ switching: true });
    try {
      kits[to] ??= await loadKit(to);
      while (busy) await new Promise((r) => setTimeout(r, 5));
      scene.remove(kit.scene);
      kit = kits[to];
      scene.add(kit.scene);
      orbit.maxDistance = to === "skates" ? 5 : 3.2;
      set({ mode: to, run: false, chase: to === "skates" });
      kit.wardrobe?.wear(get().hat);
      respawn(true);
      pops.confetti(headPos(0.05), 24);
      sfx.tada();
    } catch (e) {
      console.error(e);
      pops.say(headPos(0.1), "NO SKATES");
    }
    set({ switching: false });
  }
  const on = (name, fn) => controller.on(name, () => playing() && (touched(), fn()));
  on("reset", () => respawn(true));
  on("throwSock", () => kit.sock && throwAnywhere());
  on("groundPick", startFetch);
  on("kick", toggleKick);
  on("locoToggle", () => switchMode());
  on("hat", nextHat);
  on("photo", photo);
  on("menu", () => (get().photo ? set({ photo: null }) : gameApi.pause()));
  on("chaseToggle", () => set({ chase: !get().chase }));
  for (const [key, name] of Object.entries({ sitToggle: "sit", bow: "bow", waddle: "waddle", realduck: "realduck", nap: "nap", quack: "speak", tilt: "tilt" })) on(key, () => act(name));

  // Click the robot to pet it; a drag turns the camera. The floor does nothing: a stray click should not start a fetch.
  const el = renderer.domElement, ray = new THREE.Raycaster(), floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hit = new THREE.Vector3(), back = new THREE.Vector3();
  const aim = (e) => {
    const r = el.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera);
    kit.poses.at(kit.sim.root, 1);
    back.set(kit.poses.v.x, kit.poses.v.z, -kit.poses.v.y);
    return ray.ray.distanceToPoint(headPos(0)) < PET_REACH || ray.ray.distanceToPoint(back) < PET_REACH;
  };
  let down = null;
  el.addEventListener("pointerdown", (e) => (down = down || !e.isPrimary || e.button ? null : [e.clientX, e.clientY, performance.now()]));
  el.addEventListener("pointercancel", () => (down = null));
  el.addEventListener("pointermove", (e) => {
    if (down || e.pointerType !== "mouse" || !playing()) return;
    el.style.cursor = aim(e) ? "grab" : "";
    if (ray.ray.intersectPlane(floor, hit)) { cursor = [hit.x, -hit.z]; cursorAt = time; }
  });
  el.addEventListener("pointerup", (e) => {
    const d = down;
    down = null;
    if (!d || !playing() || Math.hypot(e.clientX - d[0], e.clientY - d[1]) > CLICK_PX || performance.now() - d[2] > CLICK_MS) return;
    if (!get().settling && aim(e)) pet();
  });

  // Where the head points when nothing else needs it.
  function lookTarget(p, cmd, driving) {
    const { robot, lookAt: at, sock, fetcher } = kit, want = [0, 0, 0, 0], L = robot.drive.look ?? {};
    const put = (n, v) => { if (n in at) want[at[n]] = clamp(v, ...L[n]); };
    if (driving) { put("head_yaw", 0.6 * cmd[2]); return want; }
    let yaw = 0.5 * Math.sin(time * 0.7) * Math.max(0, Math.sin(time * 0.23)), pitch = 0.12 * Math.sin(time * 0.9);
    const t = time - cursorAt < 4 ? cursor : sock?.mesh.visible ? fetcher.toyPose() : null;
    if (t) {
      const b = wrap(Math.atan2(t[1] - p.y, t[0] - p.x) - p.yaw), far = Math.hypot(t[0] - p.x, t[1] - p.y);
      if (Math.abs(b) < 1.7 && far > 0.12) { yaw = b; pitch = clamp(0.35 - 0.4 * far, -0.2, 0.3); }
    }
    put("head_yaw", yaw);
    put("head_pitch", pitch);
    return want;
  }

  // --- one 50 Hz control step
  async function control() {
    const { sim, brain, fetcher, sock, robot, poses } = kit;
    time += sim.dt;
    if (dropAt) {
      sim.placeToy(dropAt[0], dropAt[1], Math.random() * 2 * Math.PI, 0.22);
      poses.snap(sim.data);
      sock.mesh.visible = true;
      sfx.pop();
      dropAt = null;
      startFetch();
    }
    let cmd = controller.getCommand(), driving = controller.anyActive() && !controller.locked, run = keyboard.pressed.run || get().run;
    if (get().run && !get().touchMode && !controller.locked) {
      if (driving && cmd[0] < 0) stopRun(); // the back key ends the zoomies
      else if (!driving) { ({ cmd, run, turning } = zoomies(sim.pose(), kit.half, robot.drive, turning)); driving = true; }
    }
    const alone = auto && !driving && !controller.locked && (time < auto.until || (auto = null));
    if (alone) { ({ cmd, run } = auto.step(sim.pose(), robot.drive)); driving = true; }
    const steering = mode === "kick" && driving && cmd[0] >= 0; // while kicking, left and right bend the line; back stops
    if (steering) touched();
    else if (driving) { endKick(); mode = "drive"; restAt = time; praiseUntil = 0; wantFetch = false; if (alone) lastInput = time; else touched(); }
    if (mode === "drive" && !driving && time - restAt > 0.3) mode = "idle";
    if (wantFetch) {
      if (brain.doing) brain.stand();
      else if (brain.still > 0.2 || (!brain.fast && !hadRun)) {
        sim.handOver(brain.walk);
        fetcher.start(HOME);
        mode = "fetch";
        wantFetch = false;
      }
    }

    hadRun = brain.fast || (hadRun && brain.still < 0.2); // let it come to a stop first
    const p = sim.pose();
    if (mode === "fetch") {
      await fetcher.step();
      say(STATES[fetcher.state]);
      if (fetcher.state === DONE && onMat()) {
        set({ fetched: get().fetched + 1 });
        sfx.tada();
        const [x, y] = fetcher.toyPose();
        pops.confetti(back.set(x, 0.03, -y).clone());
        pops.hearts(headPos(0.03), 5);
      }
      if (fetcher.over) {
        mode = "idle";
        praiseUntil = time + 2.5;
        lastInput = time;
        brain.reset();
        sim.running = brain.walk;
        if (fetcher.state === DONE) brain.play("bow"); // "again!"
      }
    } else if (mode === "kick") {
      const k = kit.kicker, was = k.state;
      await k.step(brain, steering ? clamp(cmd[2] / robot.drive.turn, -1, 1) : 0, kit.half);
      if (k.state === KICK && was !== KICK) { poses.snap(sim.data); kit.ball.visible = true; sfx.pop(); }
      if (k.kicks !== kicks) { kicks = k.kicks; set({ kicks }); sfx.kick(); }
      lastInput = time;
      say(k.state === KICK ? "kicking" : "getting ready");
      if (k.over) endKick();
    } else {
      const safe = mindTheWalls(p, kit.half, mode === "drive" ? cmd : [0, 0, 0], run, robot.drive);
      await brain.step(safe.cmd, { run: safe.run, look: lookTarget(p, cmd, mode === "drive") });
      const quiet = mode === "idle" && !brain.doing && !wantFetch;
      if (mode === "drive") say(robot.drive.minForward ? "skating" : brain.fast || (get().run && !get().touchMode) ? "running" : auto ? "stroll" : "you drive");
      else if (brain.doing) say(brain.doing);
      else if (time > praiseUntil) say("waiting");
      if (quiet && playing()) {
        if (time - lastInput > NAP_AFTER && brain.can("nap")) brain.play("nap");
        else if (time > nextFidget) {
          nextFidget = time + 7 + 8 * Math.random();
          brain.gestureNow(pick(["tilt", "tiltBack"]));
          if (Math.random() < 0.5) sfx.curious();
        }
      } else nextFidget = Math.max(nextFidget, time + 4);
      if (brain.move?.name === "nap" && !brain.move.leaving && time > nextZ) { nextZ = time + 1.8; pops.zzz(headPos(0.05)); sfx.snore(); }
      const sockOut = !!sock?.mesh.visible && !onMat();
      if (sockOut !== get().sockOut) set({ sockOut });
      const doing = brain.move?.leaving ? null : brain.doing;
      if (doing !== get().doing) set({ doing });
    }
    if (sim.fallen()) {
      say("oops");
      if (!fellAt) { sfx.oops(); fellAt = time; }
      if (time - fellAt > 1.5) respawn();
    } else fellAt = 0;
    if (!kit.fetcher && Math.max(Math.abs(p.x), Math.abs(p.y)) > kit.half - 0.25) { sfx.oops(); respawn(); } // skates cannot back out of a wall
    else poses.push(sim.data);

    const q = sim.pose();
    speed += 0.1 * (Math.hypot(q.x - p.x, q.y - p.y) / sim.dt - speed);
    if (get().playing) for (const f of kit.feet) {
      const z = sim.data.site_xpos[3 * f.id + 2];
      if (z > 0.009) f.up = true;
      else if (f.up && z < 0.005) { f.up = false; sfx.step(speed > 0.5); }
    }
    if (dashFrom && !(get().playing && !get().photo)) dashFrom += sim.dt; // the clock waits too
    if (dashFrom && !get().dashDone) { const s = Math.floor(time - dashFrom); if (s !== get().dash) set({ dash: s }); }
  }

  function meetDucks(dt) {
    const p = kit.sim.pose(), n = kit.ducklings.update(dt, p);
    if (!n) return;
    const found = kit.ducklings.found, total = kit.ducklings.total;
    sfx.squeak(found);
    pops.say(headPos(0.09), "SQUEAK!", "#ffe14d", 0.13);
    dashFrom ||= time;
    set({ ducks: found });
    if (found < total) return;
    sfx.tada();
    pops.confetti(headPos(0.05), 70);
    kit.brain.gestureNow("speak");
    if (get().mode === "skates") {
      const s = Math.round((time - dashFrom) * 10) / 10, best = get().best ?? Infinity;
      const first = get().best == null;
      set({ dashDone: true, dash: s, best: Math.min(best, s), crowned: first });
      store.write(BEST_KEY, Math.min(best, s));
      if (first) wear("crown");
    } else set({ dashDone: true });
  }

  const saved = Number(store.read(BEST_KEY));
  if (saved > 0) set({ best: saved });
  const hat = store.read(HAT_KEY);
  if (HATS.includes(hat) && (hat !== "crown" || saved > 0)) { kit.wardrobe?.wear(hat); set({ hat }); }
  kit.sim.reset();
  kit.poses.snap(kit.sim.data);
  set({ canSkate: !!modes.skates, ducksTotal: kit.ducklings.total });

  // --- frame loop
  let owed = 0, busy = false, reveal = 0, alpha = 1, offset = innerWidth > 700 ? 0.17 : 0, lift = 0;
  const follow = new THREE.Vector3(), delta = new THREE.Vector3();
  async function catchUp(n) {
    busy = true;
    try {
      for (let i = 0; i < n; i++) await control();
    } catch (e) {
      console.error(e);
      set({ boot: "error", step: e.message || String(e), playing: false });
      return; // stay busy: nothing sensible to simulate any more
    }
    busy = false;
  }
  gameApi.frame = (dt) => {
    const { sim, poses, rig, sock } = kit;
    controller.update(dt);
    if (!busy && !get().switching) {
      owed = Math.min(owed + dt, 0.1); // a slow device runs in slow motion rather than stalling
      const n = Math.floor(owed / sim.dt);
      owed -= n * sim.dt;
      if (n) catchUp(n);
    } else owed = Math.min(owed + dt, 0.1);
    alpha = clamp(owed / sim.dt, 0, 1);
    for (const b of rig.bodies) poses.apply(b.g, b.id, alpha);
    if (sock?.mesh.visible) sock.update(poses, alpha);
    if (kit.ball?.visible) poses.apply(kit.ball, sim.ballId, alpha);
    for (const t of kit.trails) { poses.at(t.id, alpha); t.update(poses.v.x, -poses.v.y); }
    if (get().playing) meetDucks(dt);
    pops.update(dt);
    kit.wardrobe?.update(dt, speed);
    if (kit.pointer) {
      const p = sim.pose(), d = kit.ducklings.nearest(p.x, p.y), a = d ? Math.atan2(d.y - p.y, d.x - p.x) : 0;
      kit.pointer.visible = !!d && get().playing && d.far > 0.9;
      kit.pointer.position.set(p.x + 0.3 * Math.cos(a), p.y + 0.3 * Math.sin(a), 0.003);
      kit.pointer.rotation.z = a;
      kit.pointer.scale.setScalar(1.1 + 0.15 * Math.sin(performance.now() / 160));
    }
    rolling(get().playing && get().mode === "skates" && !fellAt ? speed : 0);

    poses.at(sim.root, alpha);
    follow.set(poses.v.x, 0.08, -poses.v.y);
    delta.copy(follow).sub(focus);
    if (delta.length() > 2) delta.multiplyScalar(1); // a respawn: jump there
    else delta.multiplyScalar(1 - Math.exp(-dt * 5));
    focus.add(delta);
    camera.position.add(delta);
    orbit.target.copy(focus);
    if (get().chase && !down) {
      const p = sim.pose(), r = Math.hypot(camera.position.x - focus.x, camera.position.z - focus.z);
      const cur = Math.atan2(camera.position.z - focus.z, camera.position.x - focus.x), want = Math.atan2(Math.sin(p.yaw), -Math.cos(p.yaw));
      const a = cur + wrap(want - cur) * (1 - Math.exp(-dt * 2.5));
      const far = get().mode === "skates" ? r + (1.25 - r) * (1 - Math.exp(-dt * 0.8)) : r;
      camera.position.x = focus.x + far * Math.cos(a);
      camera.position.z = focus.z + far * Math.sin(a);
    }
    orbit.update();
    // On the title the robot stands to the right of the words.
    const w = innerWidth, shift = !get().playing && w > 700 ? 0.17 : 0;
    offset += (shift - offset) * (1 - Math.exp(-dt * 6));
    // While playing on a phone it stands above the buttons.
    lift += ((get().playing && get().touchMode ? (portrait() ? 0.1 : 0.07) : 0) - lift) * (1 - Math.exp(-dt * 6));
    if (offset > 0.001 || lift > 0.001) camera.setViewOffset(w, innerHeight, -offset * w, lift * innerHeight, w, innerHeight);
    else if (camera.view?.enabled) camera.clearViewOffset();
    sun.target.position.copy(focus);
    sun.position.copy(focus).add(delta.set(0.7, 1.6, 0.5));
    shadow.position.set(focus.x, 0.0004, focus.z);
    grid.position.set(focus.x, 0, focus.z);
    grid.material.uniforms.uFocus.value.copy(focus);
    reveal = Math.min(1, reveal + dt / 1.6);
    grid.material.uniforms.uReveal.value = reveal;
    for (const m of kit.wallMats) { m.uniforms.uFocus.value.copy(focus); m.uniforms.uReveal.value = reveal; }
    const t = mode === "fetch" && kit.fetcher.state < PICK ? kit.fetcher.toyPose() : null;
    marker.update(dt, t && [t[0], t[1]]);
  };

  // Links that open on a move, such as ?move=kick.
  const alone = (step, seconds) => { auto = { step, until: time + seconds }; };
  const OPENERS = {
    kick: toggleKick,
    fetch: () => throwSock(0.6, 0.12),
    run: () => (get().touchMode ? alone((p, d) => { const z = zoomies(p, kit.half, d, turning); turning = z.turning; return z; }, 30) : toggleRun()),
    walk: () => {
      kit.ducklings.list.forEach((d, i) => Object.assign(d, { x: 0.8 + 0.4 * i, y: i % 2 ? 0.25 : -0.25 })); // waiting along the way
      alone((p, d) => stroll(p, kit.half, d, kit.ducklings.nearest(p.x, p.y)), 40);
    },
    skate: async () => { await switchMode("skates"); if (get().mode === "skates") alone((p, d) => stroll(p, kit.half, d), 30); },
    cuddle: () => { act("sit"); setTimeout(() => playing() && pet(), 1800); },
    ...Object.fromEntries(["realduck", "waddle", "bow", "sit", "nap", "speak", "tilt"].map((name) => [name, () => act(name)])),
  };
  const asked = new URLSearchParams(location.search).get("move"), opener = Object.hasOwn(OPENERS, asked ?? "") ? OPENERS[asked] : null;

  function start(first) {
    controller.setLocked(false);
    set({ playing: true, settling: true });
    lastInput = time;
    setTimeout(() => set({ settling: false }), 700);
    setTimeout(first, 500);
  }
  Object.assign(gameApi, {
    play: () => { unlock(); start(() => get().playing && speak()); },
    pause: () => { controller.setLocked(true); set({ playing: false }); },
    mute: () => { const m = !get().muted; setMuted(m); set({ muted: m }); },
    throwAnywhere, throwSock, startFetch, toggleKick: () => { if (playing()) { touched(); toggleKick(); } }, toggleRun: () => { if (playing() && !fellAt) { touched(); toggleRun(); } }, act, pet, switchMode, newDucks, nextHat, photo,
    respawn: () => respawn(true),
    camera, orbit, kit: () => kit,
  });
  set({ boot: "ready", step: "", progress: 1 });
  if (opener) {
    unlockLater();
    start(async () => { if (playing()) { await opener(); set({ used: false }); } }); // keep the hint up: nobody has touched anything yet
  }
  // Get the skates ready while the title is up, so putting them on is instant.
  if (modes.skates) setTimeout(() => loadKit("skates").catch(() => {}), 1000);
}
