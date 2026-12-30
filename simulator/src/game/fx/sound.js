// Every sound is made here with the Web Audio API; there are no audio files.
let ac = null, out = null, roll = null, muted = false;

export function unlock() { // must follow a click or key press
  if (!ac) {
    const AC = window.AudioContext ?? window.webkitAudioContext;
    if (!AC) return;
    ac = new AC();
    out = ac.createGain();
    out.gain.value = muted ? 0 : 0.5;
    out.connect(ac.destination);
  }
  if (ac.state === "suspended") ac.resume().catch(() => {});
}
// When the game starts without a click, the browser allows sound only after the first one.
export function unlockLater() {
  const kinds = ["pointerup", "keydown"], go = () => { unlock(); for (const k of kinds) removeEventListener(k, go, true); };
  for (const k of kinds) addEventListener(k, go, true);
}
export function setMuted(m) {
  muted = m;
  if (out) out.gain.setTargetAtTime(m ? 0 : 0.5, ac.currentTime, 0.02);
}

// One voiced note: pitch slides f0 -> f1 -> f2, a resonance gives it the nasal duck colour.
function note(at, dur, [f0, f1, f2], { type = "sawtooth", vol = 0.3, formant = 1100, q = 4 } = {}) {
  const t = ac.currentTime + at, o = ac.createOscillator(), f = ac.createBiquadFilter(), g = ac.createGain();
  o.type = type;
  o.frequency.setValueAtTime(f0, t);
  o.frequency.exponentialRampToValueAtTime(f1, t + dur * 0.35);
  o.frequency.exponentialRampToValueAtTime(f2, t + dur);
  f.type = "bandpass";
  f.frequency.setValueAtTime(formant * 0.8, t);
  f.frequency.linearRampToValueAtTime(formant * 1.25, t + dur * 0.4);
  f.frequency.linearRampToValueAtTime(formant * 0.7, t + dur);
  f.Q.value = q;
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(vol, t + 0.015);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(type === "sine" ? g : f);
  f.connect(g);
  g.connect(out);
  o.start(t);
  o.stop(t + dur + 0.02);
}
function tap(vol, freq) {
  const t = ac.currentTime, o = ac.createOscillator(), g = ac.createGain();
  o.frequency.setValueAtTime(freq, t);
  o.frequency.exponentialRampToValueAtTime(freq * 0.4, t + 0.04);
  g.gain.setValueAtTime(vol, t);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.05);
  o.connect(g).connect(out);
  o.start(t);
  o.stop(t + 0.06);
}
const live = (fn) => (...a) => { if (ac && !muted) fn(...a); };
const vary = () => 0.93 + Math.random() * 0.14;

export const sfx = {
  speak: live(() => { // half quack, half woof
    const k = vary();
    note(0, 0.17, [300 * k, 420 * k, 210 * k], { vol: 0.75, formant: 1250, q: 3 });
    note(0.34, 0.22, [260 * k, 380 * k, 150 * k], { vol: 0.8, formant: 800, q: 2 });
  }),
  chirp: live(() => { const k = vary(); note(0, 0.11, [900 * k, 1500 * k, 1250 * k], { type: "sine", vol: 0.14 }); note(0.13, 0.14, [1200 * k, 1900 * k, 1500 * k], { type: "sine", vol: 0.14 }); }),
  curious: live(() => note(0, 0.28, [520 * vary(), 600, 1050], { type: "sine", vol: 0.13 })),
  squeak: live((n = 0) => note(0, 0.16, [700 * 1.06 ** n, 1300 * 1.06 ** n, 900 * 1.06 ** n], { vol: 0.5, formant: 1900, q: 5 })),
  pop: live(() => note(0, 0.09, [300, 700, 500], { type: "sine", vol: 0.2 })),
  snore: live(() => note(0, 0.9, [95, 130, 80], { vol: 0.28, formant: 420, q: 2 })),
  oops: live(() => note(0, 0.5, [500, 330, 130], { type: "sine", vol: 0.2 })),
  tada: live(() => [523, 659, 784, 1047].forEach((f, i) => note(0.09 * i, i === 3 ? 0.4 : 0.12, [f, f, f], { type: "sine", vol: 0.16 }))),
  shutter: live(() => { tap(0.3, 1900); setTimeout(() => ac && tap(0.25, 1200), 70); }),
  kick: live(() => tap(0.4, 320)),
  step: live((hard) => tap(hard ? 0.16 : 0.07, 190 + Math.random() * 60)),
};

// Skate wheels on the floor: filtered noise that follows the speed.
export function rolling(speed) {
  if (!ac) return;
  if (!roll) {
    if (speed < 0.05) return;
    const b = ac.createBuffer(1, ac.sampleRate, ac.sampleRate), d = b.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    const s = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain();
    s.buffer = b; s.loop = true;
    f.type = "bandpass"; f.Q.value = 0.8;
    g.gain.value = 0;
    s.connect(f).connect(g).connect(out);
    s.start();
    roll = { f, g };
  }
  roll.g.gain.setTargetAtTime(Math.min(speed, 1.2) * 0.07, ac.currentTime, 0.08);
  roll.f.frequency.setTargetAtTime(350 + 900 * speed, ac.currentTime, 0.08);
}
