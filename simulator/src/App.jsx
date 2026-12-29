// Layers in z order: scene (1), halftone (2), CRT (5), HUD and touch (9-12),
// title (30), credits (40).
import { useEffect } from "react";
import GameCanvas from "./scene/GameCanvas.jsx";
import { Halftone, CrtOverlay } from "./ui/Overlays.jsx";
import Hud from "./ui/Hud.jsx";
import Title from "./ui/Title.jsx";
import Credits from "./ui/Credits.jsx";
import Photo from "./ui/Photo.jsx";
import TouchOverlay from "./ui/TouchOverlay.jsx";
import { useGame } from "./store.js";

export default function App() {
  useEffect(() => {
    // Touch detection, latching: a coarse pointer or any real touch.
    const arm = () => {
      window.__microduckTouched = true;
      useGame.setState({ touchMode: true });
    };
    if (matchMedia("(pointer: coarse)").matches) arm();
    window.addEventListener("touchstart", arm, { once: true, passive: true });
    return () => window.removeEventListener("touchstart", arm);
  }, []);
  return (
    <>
      <GameCanvas />
      <Halftone />
      <CrtOverlay />
      <Hud />
      <TouchOverlay />
      <Title />
      <Credits />
      <Photo />
    </>
  );
}
