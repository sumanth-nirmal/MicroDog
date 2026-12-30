import Box from "@mui/material/Box";
import { useGame, gameApi } from "../store.js";
import { ComicButton, ComicTitle, CREAM, COMIC_ORANGE } from "./comic.jsx";

export const LINKS = {
  simulator: "https://huggingface.co/spaces/pollen-robotics/microduck-simulator",
  microduck: "https://github.com/pollen-robotics/microduck_rl",
  repo: "https://github.com/sumanth-nirmal/MicroDog",
};
const linkSx = { color: "#fff", textDecorationColor: COMIC_ORANGE, textUnderlineOffset: "3px" };

export default function Title() {
  const { boot, step, progress, playing, robot } = useGame();
  if (playing) return null;
  return (
    <Box component="main" sx={{ position: "fixed", inset: 0, zIndex: 30, display: "flex", flexDirection: "column", justifyContent: "space-between", p: { xs: "1.5rem", sm: "2.5rem 3rem" }, pointerEvents: "none", background: "linear-gradient(to bottom, rgba(8,8,12,.72), rgba(8,8,12,0) 45%, rgba(8,8,12,0) 55%, rgba(8,8,12,.88))", "& a, & button": { pointerEvents: "auto" } }}>
      <Box sx={{ maxWidth: "36rem" }}>
        <ComicTitle component="h1" tone="dark" fontSize="clamp(3.2rem, 11vw, 6.5rem)" lines={[robot?.name ?? "MicroDog"]} />
        <Box component="p" sx={{ m: "1rem 0 0", fontSize: "1.15rem", color: CREAM, maxWidth: "26rem" }}>
          {robot?.tagline ?? "The dog that thinks it's a duck"}. Throw it a sock, kick a ball, pet it, take it skating, and round up its ducklings.
        </Box>
      </Box>
      <Box sx={{ display: "flex", flexWrap: "wrap", gap: "1.25rem 2.5rem", alignItems: "flex-end", justifyContent: "space-between" }}>
        <Box sx={{ minHeight: "4rem", display: "flex", alignItems: "center", gap: "1.5rem" }}>
          {boot === "ready" && <ComicButton id="play" size="medium" onDark onClick={() => gameApi.play()}>Play</ComicButton>}
          {boot === "loading" && (
            <Box role="status" sx={{ width: "15rem" }}>
              <Box sx={{ fontSize: ".95rem", mb: ".5rem", color: CREAM }}>{step}</Box>
              <Box sx={{ height: 8, border: `2px solid ${CREAM}` }}>
                <Box sx={{ height: "100%", width: `${100 * progress}%`, background: COMIC_ORANGE, transition: "width .4s" }} />
              </Box>
            </Box>
          )}
          {boot === "error" && <Box role="alert" sx={{ maxWidth: "26rem", color: CREAM }}>The simulator could not start: {step}</Box>}
          <Box component="a" href={LINKS.repo} target="_blank" rel="noopener noreferrer" sx={{ ...linkSx, fontSize: "1.1rem", whiteSpace: "nowrap" }}>See it on GitHub</Box>
        </Box>
        <Box component="p" sx={{ m: 0, maxWidth: "27rem", fontSize: ".95rem", lineHeight: 1.5, color: "rgba(255,255,255,.85)" }}>
          Built on <Box component="a" href={LINKS.simulator} target="_blank" rel="noopener noreferrer" sx={linkSx}>Pollen Robotics' Microduck simulator</Box>, with parts from their <Box component="a" href={LINKS.microduck} target="_blank" rel="noopener noreferrer" sx={linkSx}>Micro Duck</Box>. A fan project, not affiliated with Pollen Robotics.{" "}
          <Box component="button" type="button" onClick={() => useGame.setState({ creditsOpen: true })} sx={{ ...linkSx, background: "none", border: 0, p: 0, font: "inherit", textDecoration: "underline", cursor: "pointer" }}>Full credits</Box>
        </Box>
      </Box>
    </Box>
  );
}
