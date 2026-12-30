// Bridge between the game core and the React UI: the game writes what the UI
// shows with useGame.setState, the UI calls gameApi for what the user wants.
import { create } from "zustand";

export const useGame = create(() => ({
  boot: "loading", // "loading" | "ready" | "error"
  step: "Starting", // what is loading, or the error text
  progress: 0, // 0..1
  playing: false,
  settling: false, // just started: a second click on Play must not press what is behind it
  creditsOpen: false,
  robot: null, // robot.json once loaded
  activity: "", // what the robot is doing, in words
  fetched: 0,
  sockOut: false,
  touchMode: false,
  chase: false,
  mode: "walk", // "walk" | "skates"
  switching: false, // the other body is loading
  canSkate: false,
  doing: null, // the move being held or played
  run: false, // run button; Shift on a keyboard
  muted: false,
  ducks: 0, ducksTotal: 0,
  dash: 0, // skating: seconds since the first duckling
  dashDone: false, best: null, crowned: false,
  petted: false,
  hat: "none", // see game/fx/hats.js
  photo: null, // data URL of the last snapshot, while it is shown
  kicking: false, kicks: 0,
  used: false, // the player has found the controls, so the hint can go
}));

export const gameApi = {};

if (typeof window !== "undefined") Object.assign(window, { __store: useGame, __gameApi: gameApi });
