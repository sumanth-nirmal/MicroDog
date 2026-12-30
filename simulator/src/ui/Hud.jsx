// In-game HUD in Pollen's comic-panel style: what the robot is doing, what it
// has collected, and a button for every move, each with its key.
import { useEffect, useState } from "react";
import Box from "@mui/material/Box";
import { useGame, gameApi } from "../store.js";
import { LINKS } from "./Title.jsx";
import { ANTON, COMIC_INK, COMIC_ORANGE, CREAM } from "./comic.jsx";

const plate = { border: `2px solid ${CREAM}`, background: "rgba(8,8,12,.72)", color: CREAM, boxShadow: `inset 0 0 0 1px ${COMIC_INK}` };
const btn = {
  ...plate, appearance: "none", minHeight: 44, px: { xs: ".7rem", md: ".85rem" }, borderRadius: 0, cursor: "pointer", fontFamily: ANTON, fontSize: ".98rem", letterSpacing: ".04em", whiteSpace: "nowrap", display: "inline-flex", alignItems: "center", gap: ".5rem", touchAction: "manipulation",
  "&:hover": { background: "rgba(255,122,47,.25)" }, "&:active": { background: COMIC_ORANGE, color: COMIC_INK }, "&:focus-visible": { outline: `2px dashed ${CREAM}`, outlineOffset: 3 },
  "&[aria-pressed=true]": { background: CREAM, color: COMIC_INK },
  "& kbd": { font: "600 .75rem system-ui, sans-serif", letterSpacing: 0, border: "1px solid currentColor", borderRadius: "3px", px: ".3rem", py: ".1rem", opacity: 0.75 },
};
function Btn({ k, children, onClick, ...p }) {
  const keys = !useGame((s) => s.touchMode);
  return <Box component="button" type="button" sx={btn} {...p} onClick={(e) => { onClick(e); e.currentTarget.blur(); }}>{children}{k && keys && <kbd aria-hidden>{k}</kbd>}</Box>;
}
const Repo = () => <Box component="a" href={LINKS.repo} target="_blank" rel="noopener noreferrer" sx={{ ...btn, textDecoration: "none" }}>GitHub</Box>;
const LABEL = {
  "walk to sock": "Going for the sock", "line up": "Lining up", stop: "Holding still", "pick up": "Picking it up", "got it": "Got it!", carry: "Bringing it home", "put down": "Putting it down", "step back": "Stepping back", done: "Good dog!", "gave up": "Lost the sock", "try again": "Trying again",
  waiting: "Waiting for a sock", "you drive": "You're driving", stroll: "Out for a stroll", running: "Zoomies!", skating: "Skating!", oops: "Oops", sit: "Good sit!", bow: "Play with me!", waddle: "Waddle parade", realduck: "I'm a real duck!", "getting ready": "Finding room", kicking: "Goal machine!", nap: "Napping",
};
const time = (s) => `${s.toFixed(s % 1 ? 1 : 0)} s`;

const FLAT = "@media (orientation: landscape) and (max-height: 500px)"; // a phone on its side

export default function Hud() {
  const { playing, activity, fetched, sockOut, touchMode, chase, mode, switching, canSkate, doing, muted, ducks, ducksTotal, dash, dashDone, best, used, crowned, hat, kicking, kicks, run, settling } = useGame();
  // On a phone the duckling card covers the robot, so it leaves after a few seconds.
  const [tucked, setTucked] = useState(false);
  useEffect(() => {
    setTucked(false);
    if (!dashDone || !touchMode || mode === "skates") return;
    const t = setTimeout(() => setTucked(true), 4000);
    return () => clearTimeout(t);
  }, [dashDone, touchMode, mode]);
  if (!playing) return null;
  const skates = mode === "skates", idle = ["waiting", "you drive", "stroll", "running", "sit", "nap"].includes(activity);
  const stat = { ...plate, minHeight: 36, px: ".8rem", display: "flex", alignItems: "center", fontFamily: ANTON, fontSize: ".95rem", whiteSpace: "nowrap" };
  const status = skates && activity === "waiting" ? "Ready to roll" : LABEL[activity] ?? "";
  const hint = skates
    ? touchMode ? "Push the stick up to skate, sideways to steer. Collect the ducklings!" : "Hold W or ↑ to skate, A and D to steer. Collect the ducklings!"
    : touchMode ? "Tap Throw for a sock. Tap the dog to pet it." : "Throw a sock with F. Click the dog to pet it. WASD or arrows to walk, with Shift to run, drag to look around, Space to start over.";
  const tip = (!used || (skates && !ducks)) && (
    <Box component="p" sx={{ m: "0 auto", maxWidth: "min(34rem, calc(100vw - 2rem))", ...(touchMode ? { position: "fixed", zIndex: 9, left: "50%", transform: "translateX(-50%)", width: "max-content", top: "7.6rem", [FLAT]: { top: "4.4rem" } } : { mb: ".5rem" }), textAlign: "center", fontSize: ".95rem", lineHeight: 1.4, color: CREAM, textShadow: "0 1px 4px #000", pointerEvents: "none" }}>{hint}</Box>
  );
  return (
    <>
      <Box sx={{ position: "fixed", zIndex: 13, top: "1rem", left: "1rem", right: "1rem", display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: ".6rem", pointerEvents: "none", "& > *": { pointerEvents: "auto" } }}>
        <Box sx={{ display: "flex", flexDirection: touchMode ? "column" : "row", gap: ".5rem" }}>
          <Btn onClick={() => gameApi.pause()}>Menu</Btn>
          <Btn aria-pressed={!muted} onClick={() => gameApi.mute()}>{muted ? "Sound off" : "Sound on"}</Btn>
          {!touchMode && <Repo />}
        </Box>
        {status && <Box role="status" sx={{ ...plate, position: { xs: "static", md: "absolute" }, left: "50%", transform: { md: "translateX(-50%)" }, background: CREAM, color: COMIC_INK, border: `2px solid ${COMIC_INK}`, boxShadow: `4px 4px 0 ${COMIC_ORANGE}`, px: ".9rem", py: ".55rem", fontFamily: ANTON, fontSize: "1.05rem", textAlign: "center" }}>{switching ? "Changing shoes" : status}</Box>}
        <Box sx={{ display: "flex", flexDirection: "column", gap: ".4rem", alignItems: "flex-end" }}>
          {!skates && <Box sx={stat}>Socks {fetched}</Box>}
          {!skates && kicks > 0 && <Box sx={stat}>Kicks {kicks}</Box>}
          {tucked ? <Btn onClick={() => gameApi.newDucks()}>Hide ducklings</Btn> : <Box sx={stat}>Ducklings {ducks}/{ducksTotal}</Box>}
          {skates && ducks > 0 && <Box sx={stat}>{time(dash)}</Box>}
          {skates && best != null && <Box sx={{ ...stat, opacity: 0.8 }}>Best {time(best)}</Box>}
        </Box>
      </Box>
      {dashDone && !tucked && (
        <Box role="status" sx={{ position: "fixed", zIndex: 12, ...(touchMode ? { top: "8.5rem", [FLAT]: { top: "4.4rem" } } : { bottom: "8.5rem" }), left: "50%", transform: "translateX(-50%) rotate(-2deg)", background: COMIC_ORANGE, color: COMIC_INK, border: `3px solid ${COMIC_INK}`, boxShadow: `5px 5px 0 ${CREAM}`, p: ".8rem 1.2rem", fontFamily: ANTON, fontSize: "1.4rem", textAlign: "center", width: "max-content", maxWidth: "calc(100vw - 2rem)" }}>
          <div>{skates ? `All ducklings in ${time(dash)}` : "One happy duck family"}</div>
          {skates && crowned && <Box sx={{ fontSize: "1rem", mt: ".2rem" }}>You won the crown!</Box>}
          <Box sx={{ mt: ".5rem" }}><Btn style={{ background: COMIC_INK }} onClick={() => gameApi.newDucks()}>Hide them again</Btn></Box>
        </Box>
      )}
      {touchMode && tip}
      <Box role="toolbar" aria-label="Moves" sx={{ position: "fixed", zIndex: 11, bottom: touchMode ? "11.2rem" : "1.1rem", left: "1rem", right: "1rem", ...(touchMode && { maxWidth: "23rem", mx: "auto", [FLAT]: { bottom: ".8rem", left: "10.4rem", right: "10.4rem", maxWidth: "none" } }), display: "flex", flexWrap: "wrap", justifyContent: "center", gap: touchMode ? ".4rem" : ".5rem", pointerEvents: "none", "& > button, & > a": { pointerEvents: settling ? "none" : "auto" } }}>
        {!touchMode && tip && <Box sx={{ flexBasis: "100%" }}>{tip}</Box>}
        {!skates && !touchMode && <Btn k={!run && "Shift + W"} aria-pressed={run} onClick={() => gameApi.toggleRun()}>{run ? "Stop" : "Run"}</Btn>}
        {!skates && <Btn k="R" aria-pressed={doing === "sit"} onClick={() => gameApi.act("sit")}>{doing === "sit" ? "Stand" : "Sit"}</Btn>}
        {!skates && <Btn k="B" onClick={() => gameApi.act("bow")}>Bow</Btn>}
        {!skates && <Btn k="V" onClick={() => gameApi.act("waddle")}>Waddle</Btn>}
        {!skates && <Btn k="U" onClick={() => gameApi.act("realduck")}>Real duck</Btn>}
        {!skates && <Btn k="K" aria-pressed={kicking} onClick={() => gameApi.toggleKick()}>{kicking ? "Stop" : "Kick ball"}</Btn>}
        <Btn k="Q" onClick={() => gameApi.act("speak")}>Speak</Btn>
        <Btn k="T" onClick={() => gameApi.act("tilt")}>Tilt</Btn>
        {!skates && <Btn k="N" aria-pressed={doing === "nap"} onClick={() => gameApi.act("nap")}>{doing === "nap" ? "Wake" : "Nap"}</Btn>}
        {!skates && sockOut && idle && <Btn k="G" onClick={() => gameApi.startFetch()}>Fetch it</Btn>}
        {!skates && !touchMode && <Btn k="F" onClick={() => gameApi.throwAnywhere()}>Throw sock</Btn>}
        <Btn k="H" aria-pressed={hat !== "none"} onClick={() => gameApi.nextHat()}>Hat</Btn>
        <Btn k="P" onClick={() => gameApi.photo()}>Photo</Btn>
        <Btn k="C" aria-pressed={chase} onClick={() => useGame.setState({ chase: !chase })}>Follow</Btn>
        {canSkate && <Btn k="M" style={{ background: COMIC_ORANGE, color: COMIC_INK }} disabled={switching} onClick={() => gameApi.switchMode()}>{switching ? "One moment" : skates ? "Skates off" : "Skates on"}</Btn>}
        {touchMode && <Repo />}
      </Box>
    </>
  );
}
