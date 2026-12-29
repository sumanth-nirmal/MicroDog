# Training MicroDog

The code the policies were trained with. It builds on Pollen Robotics'
[microduck_rl](https://github.com/pollen-robotics/microduck_rl), included here unchanged.

## Set up

You need Linux, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. 4 GB is enough. Run everything from this folder:

    (cd microduck_rl && uv sync)
    source microduck_rl/.venv/bin/activate
    python -m microdog.robot.build      # joins two ducks into one robot
    python -m microdog.view             # look at it

## Train a skill

    python -m microdog.cli train MicroDog-Walk --env.scene.num-envs 2048
    python -m microdog.cli play MicroDog-Walk --num-envs 4 --viewer native      # watch the newest result
    python -m microdog.eval_walk --checkpoint logs/rsl_rl/.../model_1500.pt     # test it

| Skill | Task | Test |
|---|---|---|
| Walk | `MicroDog-Walk` | `eval_walk` |
| Run | `MicroDog-Run` | `eval_walk --task MicroDog-Run` |
| Roller skate | `MicroDog-Skate` | `eval_skate` |
| Kick a ball | `MicroDog-Kick` | `eval_kick` |
| Pick up a sock | `MicroDog-Pick` | `eval_pick` |
| Waddle, real duck, play bow | `MicroDog-Cute` | `eval_cute --moves waddle` |

For the last row, choose the move with `MICRODOG_CUTE=waddle`, `realduck` or `bow` in front of the training command.

**One run will not give you exactly our policies.** Most of them are chains of runs, each continuing from the one before
with changed rewards. To continue from a checkpoint, add
`--agent.resume True --agent.load-run RUN_FOLDER --agent.load-checkpoint model_1500.pt`.

## Train a new skill

**A move you can draw**, such as shaking a paw. You write a short animation, and the policy learns to do it without
falling over. Start with this one, it is easier.

1. Add your move to `moves()` in `microdog/cute_clips.py`.
2. Run `python -m microdog.cute_clips NAME`. It saves a video in `logs_live/cute/` and prints whether the robot can do it.
   Change the move until you like it.
3. Copy `logs_live/cute/NAME.npz` to `microdog/robot/cute/`.
4. Train: `MICRODOG_CUTE=NAME python -m microdog.cli train MicroDog-Cute --env.scene.num-envs 2048`. If it keeps falling,
   start with softer pushes: `MICRODOG_CUTE_PUSH=0.05`.
5. Test: `python -m microdog.eval_cute --moves NAME --checkpoint logs/rsl_rl/.../model_1500.pt --video NAME.mp4`.

**A goal**, such as pushing a ball. You write the rewards, and the policy finds the move.

1. Copy the closest skill in `microdog/tasks/`: `kick.py` moves an object, `pick.py` is one timed move, `run.py` is a small
   change to walking.
2. Change the command, the observations, the rewards and the reasons to end a try early.
   `python -m microdog.robot.check` shows the robot's balance and reach, and how hard the servos work.
3. Register the task in `microdog/tasks/__init__.py`.
4. Look at it before training: `python -m microdog.cli play TASK --agent zero --num-envs 4 --viewer native`.
5. If the dog has to walk, start from a trained walk with `microdog/warm_start.py`.
6. Train a few hundred rounds and watch the result. Most mistakes are a reward that pays for something you did not mean.
   For skills that follow a speed, `microdog/plateau_stop.py` ends the run once it stops improving. Both
   files say at the top how to run them.
7. Copy the closest test and keep `sim2real_check` in it. High rewards say little about whether a real robot could do it.

To use the policy in the simulator, see [its README](../simulator/README.md#adding-a-robot).

## What we learned from walking

- **Pay most for the right speed.** We paid more for nice steps, so the dog stepped nicely, and too slowly.
- **Practise the weak directions more.** It now gets more practice in whatever it follows worst.
- **Make being a little too slow cost something.** The reward now drops faster when the speed is off.
