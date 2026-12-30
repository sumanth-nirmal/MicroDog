# MicroDog simulator

MicroDog in your browser: MuJoCo physics (WebAssembly) and the trained policies at 50 Hz (ONNX Runtime).

This is a modified copy of the
[Microduck simulator](https://huggingface.co/spaces/pollen-robotics/microduck-simulator)
by **Pollen Robotics** (Apache 2.0). See [NOTICE.md](NOTICE.md) for credits and licences.
Free, non-commercial, not affiliated with Pollen Robotics.

    npm install
    npm run dev           # play it locally
    npm test              # physics, policies and fetch, without a browser
    npm run build         # static site in dist/
    npm run build:space   # the same, for a Hugging Face Space

## Links that open on a move

Add `?move=` to the address and the dog starts right away, for example `?move=kick`. The names are `kick`, `fetch`, `skate`,
`realduck`, `run`, `walk`, `waddle`, `bow`, `cuddle`, `sit`, `nap`, `speak` and `tilt`.

## Adding a robot

Every robot is a folder in `public/robots/`, listed in `public/robots/index.json`:

| File | What it is |
|---|---|
| `robot.json` | the settings: joints, starting pose, servos, policies, moves, driving limits |
| `scene.xml` | MuJoCo model, one motor per joint, in the order of `joints` |
| `body.glb` | what you see; meshes named `<body>:<rrggbb>` in that body's frame |
| `*.onnx` | the policies. MicroDog's are kept in [`../policies/`](../policies) and copied here automatically |

The easiest start is a copy of [MicroDog's `robot.json`](public/robots/microdog/robot.json). A mistake in the file is
reported by name when the page loads. Open `?robot=<id>` to pick a robot.

A robot that only walks needs no code. A special move needs a small file like `src/core/fetch.js` or `src/core/kick.js`,
which decides when each policy runs.

The scripts in `tools/` make these files from a training scene. Each one says at the top what it does; start with
`export_robot.py`.
