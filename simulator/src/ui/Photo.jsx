import { useEffect, useRef, useState } from "react";
import Box from "@mui/material/Box";
import { useGame } from "../store.js";
import { ComicButton, CREAM, COMIC_INK } from "./comic.jsx";

const NAME = "microdog.png";
// Asked for early: the answer can take a while, and saving should follow the click at once.
const downloads = typeof window !== "undefined" ? window.claude?.use?.("downloads").catch(() => null) : null;

// How this page may save a file: through claude.ai when it runs there, else a plain download.
async function save(url) {
  if (!downloads) {
    Object.assign(document.createElement("a"), { href: url, download: NAME }).click();
    return;
  }
  const files = await Promise.race([downloads, new Promise((r) => setTimeout(r, 4000, null))]);
  if (!files) throw new Error("no downloads here");
  await files.save({ filename: NAME, data: new Blob([Uint8Array.from(atob(url.split(",")[1]), (c) => c.charCodeAt(0))], { type: "image/png" }) });
}

export default function Photo() {
  const photo = useGame((s) => s.photo), ref = useRef(null), [failed, setFailed] = useState(false);
  useEffect(() => {
    const d = ref.current;
    if (photo && !d.open) { setFailed(false); d.showModal(); }
    if (!photo && d.open) d.close();
  }, [photo]);
  const close = () => useGame.setState({ photo: null });
  return (
    <Box component="dialog" ref={ref} aria-label="Your photo" onClose={close} onClick={(e) => e.target === ref.current && close()}
      sx={{ m: "auto", p: 0, border: `4px solid ${COMIC_INK}`, background: CREAM, color: COMIC_INK, maxWidth: "min(46rem, calc(100vw - 2rem))", maxHeight: "calc(100dvh - 2rem)", overflowY: "auto", "&::backdrop": { background: "rgba(8,8,12,.7)" } }}>
      <Box sx={{ p: "1rem", display: "flex", flexDirection: "column", gap: "1rem", alignItems: "center" }}>
        {photo && <Box component="img" src={photo} alt="MicroDog in the simulator" sx={{ display: "block", maxWidth: "100%", maxHeight: "calc(100dvh - 11rem)", minHeight: "8rem" }} />}
        {failed && <Box role="status">Saving did not work here. Right-click the picture, or hold your finger on it, to keep it.</Box>}
        <Box sx={{ display: "flex", gap: "1.2rem" }}>
          <ComicButton onClick={() => save(photo).catch((e) => setFailed(e?.code !== "declined"))}>Save photo</ComicButton>
          <ComicButton onClick={close}>Close</ComicButton>
        </Box>
      </Box>
    </Box>
  );
}
