// The checks that matter: the robot loads from its settings file, the policies
// get the inputs they were trained on, it walks where it is told, and it
// brings the sock back.
import { test, before } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { nodeSim, rng } from "./node-sim.js";
import { Policy } from "../src/core/policy.js";
import { Fetch, DONE } from "../src/core/fetch.js";
import { Brain, mindTheWalls, zoomies, stroll } from "../src/core/brain.js";
import { ARENA_HALF, RINK_HALF } from "../src/game/constants.js";
import { Kick, KICK } from "../src/core/kick.js";

let sim;
before(async () => { sim = await nodeSim("microdog"); });

test("inputs, network outputs and joint targets match the training simulator", async () => {
  const rows = JSON.parse(fs.readFileSync(new URL("./reference.json", import.meta.url)));
  let worst = { input: 0, output: 0, target: 0 };
  for (const r of rows) {
    sim.data.qpos.set(r.qpos);
    sim.data.qvel.set(r.qvel);
    sim.sense();
    sim.state.jointVelPrev.set(sim.vadr.map((a) => r.prevQvel[a]));
    sim.state.lastAction.set(r.lastAction);
    sim.state.twist.set(r.twist);
    const out = await sim.policies.walk.act(sim.state);
    const diff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
    worst.input = Math.max(worst.input, diff(r.obs, sim.policies.walk.obs));
    for (let i = 0; i < 20; i++) worst.output = Math.max(worst.output, Math.abs(out[i] - r.act[i])); // head outputs are overridden while fetching
    const t = Float64Array.from(sim.home);
    sim.policies.walk.toTargets(r.act, t);
    worst.target = Math.max(worst.target, diff(r.tgt.slice(0, 24), t));
  }
  console.log("largest difference", worst, "over", rows.length, "steps");
  assert(worst.input < 1e-3 && worst.output < 2e-2 && worst.target < 1e-4);
});

for (const [name, cmd, axis, min] of [["forward", [0.3, 0, 0], 0, 0.27], ["backward", [-0.25, 0, 0], 0, -0.22], ["left", [0, 0.2, 0], 1, 0.17], ["right", [0, -0.2, 0], 1, -0.17], ["turn left", [0, 0, 1], 2, 0.85], ["turn right", [0, 0, -1], 2, -0.85]]) {
  test(`walks: ${name}`, async () => {
    sim.reset();
    const sum = [0, 0, 0];
    for (let k = 0; k < 300; k++) {
      sim.state.twist.set(cmd);
      const p = sim.pose();
      sim.advance(sim.policies.walk, await sim.policies.walk.act(sim.state));
      const q = sim.pose(), c = Math.cos(p.yaw), s = Math.sin(p.yaw), dx = q.x - p.x, dy = q.y - p.y, d = q.yaw - p.yaw;
      if (k >= 100) [dx * c + dy * s, dy * c - dx * s, Math.atan2(Math.sin(d), Math.cos(d))].forEach((v, i) => (sum[i] += v / 4));
    }
    assert(!sim.fallen());
    assert(Math.sign(min) * sum[axis] > Math.abs(min), `asked ${cmd}, got ${sum.map((v) => v.toFixed(2))}`);
  });
}

test("fetches a dropped sock from random places", async () => {
  let ok = 0;
  const n = 8;
  for (let i = 0; i < n; i++) {
    const U = rng(500 + i), a = U(-Math.PI, Math.PI), d = U(0.5, 1.5);
    sim.reset({ yaw: U(-Math.PI, Math.PI) });
    sim.placeToy(d * Math.cos(a), d * Math.sin(a), U(-Math.PI, Math.PI), 0.22); // dropped from 22 cm, as in the game
    const f = new Fetch(sim);
    f.start([0, 0]);
    for (let k = 0; k < 4500 && !f.over; k++) await f.step();
    const [x, y] = f.toyPose(), good = f.state === DONE && Math.hypot(x, y) < 0.1;
    if (!good) console.log("miss", i, "state", f.state, "tries", f.tries, x.toFixed(2), y.toFixed(2));
    ok += good;
  }
  console.log(`${ok}/${n} delivered`);
  assert(ok >= n - 1);
});

test("a bad settings file says what is wrong", () => {
  const mk = (p) => new Policy("x", { outputs: ["a"], scale: 1, inputs: [], ...p }, null, ["a"], { a: 0 }, null);
  assert.throws(() => mk({ inputs: ["smell"] }), /unknown input "smell"/);
  assert.throws(() => mk({ outputs: ["tail"] }), /"tail", which is not in "joints"/);
});

test("running, skating, play bow, waddle and back-leg stand match the training simulator", async () => {
  const skates = await nodeSim("microdog-skates");
  for (const [name, s] of [["run", sim], ["bow", sim], ["waddle", sim], ["realduck", sim], ["skate", skates]]) {
    const p = s.policies[name], worst = [0, 0, 0];
    s.data.qpos.fill(0);
    s.data.qvel.fill(0);
    for (const r of JSON.parse(fs.readFileSync(new URL(`./reference-${name}.json`, import.meta.url)))) {
      r.qpos.forEach((v, i) => (s.data.qpos[i] = v));
      r.qvel.forEach((v, i) => (s.data.qvel[i] = v));
      s.sense();
      s.state.jointVelPrev.set(s.vadr.map((a) => r.prevQvel[a]));
      s.state.lastAction = Float32Array.from(r.lastAction);
      s.state.twist.set(r.twist);
      s.state.look.fill(0);
      if (s.clips[name]) s.setClip(s.clips[name], r.frame);
      const act = await p.act(s.state), t = Float64Array.from(s.home);
      p.toTargets(r.act, t, s.base);
      [[p.obs, r.obs], [act, r.act], [p.idx.map((i) => t[i]), r.tgt]].forEach(([a, b], k) => b.forEach((v, i) => (worst[k] = Math.max(worst[k], Math.abs(v - a[i])))));
    }
    assert(worst.every((w, i) => w < (i === 1 ? 5e-3 : 2e-3)), `${name}: ${worst}`); // the clips are stored with 4 decimals
    console.log(name, "largest difference (inputs, outputs, joint targets)", worst.map((w) => w.toExponential(1)).join(" "));
  }
});

for (const id of ["microdog", "microdog-skates"]) {
  test(`${id}: two minutes of random driving and moves without a fall`, async () => {
    const s = await nodeSim(id), b = new Brain(s), U = rng(7), D = s.robot.drive, moves = Object.keys(s.robot.moves ?? {}), played = new Set();
    for (let e = 0; e < 70; e++) {
      const go = U() < 0.6 || !moves.length, cmd = go ? [U() < 0.75 ? D.forward : D.backward, 0, U() < 0.5 ? 0 : U() < 0.5 ? D.turn : -D.turn] : [0, 0, 0], run = U() < 0.5;
      if (!go) b.play(moves[Math.floor(U(0, moves.length))]);
      if (U() < 0.3) b.gestureNow("nuzzle");
      for (let k = 0; k < U(60, 120); k++) {
        await b.step(cmd, { run });
        if (b.move) played.add(b.move.name);
        assert(!s.fallen(), `fell during ${go ? `drive ${cmd}` : b.doing}`);
      }
    }
    assert.equal(played.size, moves.length);
  });
}

test("fetches after a run and a sit", async () => {
  const b = new Brain(sim), f = new Fetch(sim);
  sim.reset();
  for (let k = 0; k < 150; k++) await b.step([0.4, 0, 0], { run: true });
  b.play("sit");
  for (let k = 0; k < 250; k++) await b.step([0, 0, 0]);
  assert.equal(b.move?.name, "sit");
  b.stand();
  for (let k = 0; k < 120; k++) await b.step([0, 0, 0]);
  const p = sim.pose();
  sim.placeToy(p.x + 0.8, p.y + 0.3, 1, 0.22);
  sim.handOver(b.walk);
  f.start([p.x, p.y]);
  for (let k = 0; k < 60 * 50 && !f.over; k++) await f.step();
  assert.equal(f.state, DONE);
});

test("waddles, and stands up on its back legs and comes back down", async () => {
  const b = new Brain(sim);
  for (const [name, check] of [["waddle", (s) => s.far > 0.15], ["realduck", (s) => s.high > 0.14 && s.up < 0.5]]) {
    sim.reset();
    b.reset();
    b.play(name);
    const seen = { far: 0, high: 0, up: 1 };
    for (let k = 0; k < 600 && b.doing; k++) {
      await b.step([0, 0, 0]);
      const p = sim.pose();
      Object.assign(seen, { far: Math.max(seen.far, p.x), high: Math.max(seen.high, p.z), up: Math.min(seen.up, p.up) });
      assert(!sim.fallen(), `fell during ${name}`);
    }
    for (let k = 0; k < 100; k++) await b.step([0, 0, 0]);
    assert(check(seen) && sim.pose().up > 0.95, `${name}: ${JSON.stringify(seen)}`);
  }
});

test("ball kicking: inputs and network outputs match the training simulator, kick by kick", async () => {
  const k = new Kick(sim), rows = JSON.parse(fs.readFileSync(new URL("./reference-kick.json", import.meta.url))), nq = sim.home.length + 7;
  const put = (q, v) => {
    for (let i = 0; i < nq; i++) sim.data.qpos[i] = q[i];
    for (let i = 0; i < nq - 1; i++) sim.data.qvel[i] = v[i];
    for (let i = 0; i < 7; i++) sim.data.qpos[sim.ballQ + i] = q[nq + i];
    for (let i = 0; i < 6; i++) sim.data.qvel[sim.ballV + i] = v[nq - 1 + i];
  };
  let input = 0, output = 0, prev = null;
  for (const r of rows) {
    if (r.before) { put(...r.before); k.measure(); }
    put(r.qpos, r.qvel);
    sim.sense();
    sim.state.jointVelPrev.set(prev ? sim.vadr.map((a) => prev.qvel[a]) : sim.state.jointVelPrev.map(() => 0));
    sim.state.lastAction = Float32Array.from(prev ? prev.act : r.act.map(() => 0));
    if (r.before) { k.update(r.touch); k.inputs(); } else k.begin(r.lastKicker);
    const act = await k.policy.act(sim.state);
    r.obs.forEach((v, i) => (input = Math.max(input, Math.abs(v - k.policy.obs[80 + i]))));
    r.act.forEach((v, i) => (output = Math.max(output, Math.abs(v - act[i]))));
    prev = r;
  }
  console.log("largest difference: input", input, "output", output);
  assert(k.kicks >= 1 && input < 1e-3 && output < 5e-3);
});

test("kicks the ball along with alternate feet, stays off the walls, and nothing but the feet moves the ball", async () => {
  const s = await nodeSim("microdog", ARENA_HALF), k = new Kick(s), b = new Brain(s);
  for (const seed of [1, 2, 3, 4, 5, 12, 21]) {
    const U = rng(seed);
    s.reset({ x: U(-1.5, 1.5), y: U(-1.5, 1.5), yaw: U(-3, 3) });
    b.reset();
    k.start(seed % 2 ? 1 : -1);
    const feet = [];
    let last = null;
    for (let i = 0; i < 1500 && !k.over; i++) {
      await k.step(b, 0, ARENA_HALF);
      if (k.state !== KICK) continue;
      if (k.kicks > feet.length) feet.push(k.armed);
      const v = Math.hypot(s.data.qvel[s.ballV], s.data.qvel[s.ballV + 1]);
      const atWall = Math.max(Math.abs(s.data.qpos[s.ballQ]), Math.abs(s.data.qpos[s.ballQ + 1])) > ARENA_HALF - 0.1;
      if (last !== null && !atWall && !s.touch[0] && !s.touch[1]) assert(v < last + 0.03, `ball sped up on its own: ${last} -> ${v}`);
      last = v;
      assert(!s.fallen());
    }
    assert(feet.length >= 3 && feet.every((f, i) => !i || f === -feet[i - 1]), `kicks ${feet}`);
    b.reset();
    for (let i = 0; i < 150; i++) await b.step([0, 0, 0]);
    assert(s.pose().up > 0.97, "stands again");
  }
});

test("the Run button: two minutes of dashes, half of it at a run, without a fall or a wall", async () => {
  const s = await nodeSim("microdog", ARENA_HALF), b = new Brain(s);
  let turning = 0, cmd, run, fast = 0, far = 0;
  for (let k = 0; k < 120 / s.dt; k++) {
    const p = s.pose();
    ({ cmd, run, turning } = zoomies(p, ARENA_HALF, s.robot.drive, turning));
    const safe = mindTheWalls(p, ARENA_HALF, cmd, run, s.robot.drive);
    await b.step(safe.cmd, { run: safe.run });
    if (b.fast) fast += s.dt;
    far = Math.max(far, Math.abs(p.x), Math.abs(p.y));
    assert(p.up > 0.8, `tipped over after ${(k * s.dt).toFixed(1)} s`);
  }
  assert(fast > 50, `ran only ${fast.toFixed(0)} s`);
  assert(far < ARENA_HALF - 0.2, `got to ${far.toFixed(2)} m`);
});

test("slows down from a run without tipping over, at nearly any moment", async () => {
  const s = await nodeSim("microdog"), b = new Brain(s), tipped = [];
  for (let T = 95; T < 250; T += 14) for (const cmd of [[0.4, 0, 0], [0, 0, 0], [0.4, 0, 1], [0.4, 0, -1]]) {
    s.reset();
    b.reset();
    for (let k = 0; k < T + 130; k++) {
      await b.step(k < T ? [0.4, 0, 0] : cmd, { run: k < T });
      if (s.pose().up < 0.8) { tipped.push(`${(T * s.dt).toFixed(1)} s, then ${cmd}`); break; }
    }
  }
  assert(tipped.length <= 1, `tipped over after a run of ${tipped.join("; ")}`); // 1 of 48; braking harder made it 1 in 10
});

test("strolls by itself after a link: a minute on foot and on skates, without a fall or a wall", async () => {
  for (const [id, half] of [["microdog", ARENA_HALF], ["microdog-skates", RINK_HALF]]) {
    const s = await nodeSim(id, half), b = new Brain(s);
    let far = 0, way = 0, last = s.pose();
    for (let k = 0; k < 60 / s.dt; k++) {
      const p = s.pose(), { cmd, run } = stroll(p, half, s.robot.drive), safe = mindTheWalls(p, half, cmd, run, s.robot.drive);
      await b.step(safe.cmd, { run: safe.run });
      way += Math.hypot(p.x - last.x, p.y - last.y);
      last = p;
      far = Math.max(far, Math.abs(p.x), Math.abs(p.y));
      assert(p.up > 0.8, `${id} tipped over after ${(k * s.dt).toFixed(1)} s`);
    }
    assert(way > 15, `${id} went only ${way.toFixed(1)} m`);
    assert(far < half - 0.2, `${id} got to ${far.toFixed(2)} m`);
  }
});

test("comes back from a far corner of the playground to fetch", async () => {
  const s = await nodeSim("microdog", ARENA_HALF), f = new Fetch(s);
  s.reset({ x: ARENA_HALF - 0.6, y: 0.6 - ARENA_HALF, yaw: 0 });
  s.placeToy(-0.9, 0.7, 1, 0.22);
  f.start([0, 0]);
  for (let k = 0; k < 90 * 50 && !f.over; k++) { await f.step(); assert(!s.fallen()); }
  assert.equal(f.state, DONE);
});
