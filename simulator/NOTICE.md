# Credits and licences

**Simulator.** A modified copy of the
[Microduck simulator](https://huggingface.co/spaces/pollen-robotics/microduck-simulator) by Pollen Robotics, Apache 2.0
(see `LICENSE`). We replaced the duck and its skills with MicroDog and its own. These files are Pollen's, some of them
edited: `src/game/arena.js`, `src/game/controls/`, `src/game/fx/waypoint-marker.js`, `src/scene/GameCanvas.jsx`,
`src/ui/comic.jsx`, `src/ui/Overlays.jsx`, `src/ui/TouchOverlay.jsx`, `src/theme.js`.

**Robot models.** Adapted from the Micro Duck in [microduck_rl](https://github.com/pollen-robotics/microduck_rl) by Pollen
Robotics, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We simplified them and joined two ducks
into one robot with a new body. Our version has the same licence. The ball copies microduck_rl's training ball (Apache 2.0).

**Servo model.** [BAM](https://github.com/Rhoban/bam) by Marc Duclusaud, Gregoire Passault and Rhoban, Apache 2.0.

**Libraries.** MuJoCo (Apache 2.0); ONNX Runtime, three.js, React, React Three Fiber, MUI and zustand (MIT); the Anton font
(SIL Open Font License).

MicroDog is a fan project. It is not made, endorsed or sold by Pollen Robotics.
