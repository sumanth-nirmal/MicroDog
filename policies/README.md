# The trained policies

One small neural network per skill, trained in simulation and yet to be tested on a real robot.

| File | What it does | Result in simulation |
|---|---|---|
| `walk.onnx` | walks forwards, backwards and sideways, and turns | 91 to 98% of the commanded speed in each direction tested |
| `run.onnx` | runs with a bounding gait | about 1.35 m/s |
| `skate.onnx` | roller skates, steering with angled kicks of the back legs | about 1.1 m/s |
| `kick.onnx` | kicks a ball along, one front foot after the other | kept the ball for 12 seconds in 64 of 64 tests |
| `pick.onnx` | bows down to pick up a sock, or to put it down | 128 of 128 socks delivered in full fetches |
| `waddle.onnx` | waddles like a duck, following a short animation | 64 of 64 stayed up |
| `realduck.onnx` | the real duck: stands up on its back legs, following a short animation | 63 of 64 stayed up while being pushed |
| `bow.onnx` | keeps the body level in a play bow; the pose itself comes from an animation | 64 of 64 stayed up |

Sitting, napping and the small head moves have no policy. Switching between skills, opening the beak and timing the kicks
is ordinary code in the [simulator](../simulator). The robot is told where the sock and the ball are.

## Train your own

See [Train a new skill](../training/README.md#train-a-new-skill). To try your policy in the simulator, put its `.onnx` file
here in place of ours, and run `npm run dev` in [`simulator/`](../simulator).

## What goes in and out

Each network runs 50 times a second.

- **In:** `obs`, one row of raw numbers. The normalisation is already inside the file.
- **Out:** `actions`, one number per joint. Joint target in radians = action × scale + starting pose. In `waddle`,
  `realduck` and `bow`, it is added to the current frame of the animation instead.

The order of the inputs, the joints, the scales and the limits is in
[`robot.json`](../simulator/public/robots/microdog/robot.json), and for skating in
[its own `robot.json`](../simulator/public/robots/microdog-skates/robot.json).

Licence: Apache 2.0, like the code.
