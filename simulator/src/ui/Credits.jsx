import { useEffect, useRef } from "react";
import Box from "@mui/material/Box";
import { useGame } from "../store.js";
import { ComicButton, CREAM, COMIC_INK, ANTON } from "./comic.jsx";
import { LINKS } from "./Title.jsx";

const A = ({ href, children }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;

export default function Credits() {
  const open = useGame((s) => s.creditsOpen), ref = useRef(null);
  useEffect(() => {
    const d = ref.current;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  const close = () => useGame.setState({ creditsOpen: false });
  return (
    <Box component="dialog" ref={ref} aria-labelledby="credits-title" onClose={close} onClick={(e) => e.target === ref.current && close()}
      sx={{ m: "auto", p: 0, border: `4px solid ${COMIC_INK}`, background: CREAM, color: COMIC_INK, maxWidth: "min(38rem, calc(100vw - 2rem))", maxHeight: "calc(100dvh - 2rem)", overflowY: "auto", "&::backdrop": { background: "rgba(8,8,12,.7)" }, "& a": { color: "inherit" }, "& h2, & h3": { fontFamily: ANTON, fontWeight: 400, m: 0 }, "& h3": { fontSize: "1.1rem", mt: "1.2rem" }, "& p": { m: ".35rem 0 0", lineHeight: 1.5 } }}>
      <Box sx={{ p: "1.5rem" }}>
        <Box component="h2" id="credits-title" sx={{ fontSize: "2rem" }}>Credits</Box>
        <h3>Pollen Robotics</h3>
        <p>This page is a modified copy of the <A href={LINKS.simulator}>Microduck simulator</A> by Pollen Robotics, used under the <A href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0 licence</A>. The arena, controls and comic look are theirs. We removed the duck, its skills, sounds and props, and added robots described by a settings file, a servo model and the sock fetch.</p>
        <p>MicroDog is made from two Micro Ducks. The duck parts you see here come from <A href={LINKS.microduck}>microduck_rl</A> by Pollen Robotics, licensed <A href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</A>. We simplified the shapes and joined them into a four-legged robot. The robot model on this page is shared under that same licence: non-commercial use, with credit.</p>
        <h3>MicroDog</h3>
        <p>The orange body shell, the walking, running, play bow, waddle, "real duck" stand, sock-pick, skating and ball-kicking policies, the fetch, the sounds and the ducklings are MicroDog's own. The skates and wheels are Micro Duck parts, and the ball is copied from Micro Duck's training ball. The policies were trained with Pollen's microduck_rl tools and run live in your browser.</p>
        <h3>Open-source tools</h3>
        <p><A href="https://mujoco.org">MuJoCo</A> (physics), <A href="https://github.com/Rhoban/bam">BAM</A> by Rhoban (servo model), <A href="https://onnxruntime.ai">ONNX Runtime</A>, <A href="https://threejs.org">three.js</A>, React and MUI.</p>
        <p>This is a free fan project. It is not made, endorsed or sold by Pollen Robotics.</p>
        <Box sx={{ mt: "1.4rem" }}><ComicButton onClick={close}>Close</ComicButton></Box>
      </Box>
    </Box>
  );
}
