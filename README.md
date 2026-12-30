<div align="center">

# MicroDog

**The dog that thinks it's a duck.**

<img src="media/hero.webp" width="480" alt="One robot duck loses its head, two ducks snap together and get a coat, and the robot dog they become stands up on its back legs like a duck">

### [▶ Try it in the simulator](https://huggingface.co/spaces/sumanth724/MicroDog)

Runs in your browser. Free, nothing to install.

[Simulator](simulator) · [Policies](policies) · [Training](training) · [Build guide](body/BUILD.md)

</div>

I was waiting for my [Micro Duck](https://github.com/pollen-robotics/microduck) to arrive. While waiting, I
joined two of them together in simulation. One head, four legs, 25 motors, and a deep belief that it is a duck.

<table align="center">
  <tr>
    <td align="center" width="206"><h3>2</h3>printed parts</td>
    <td align="center" width="206"><h3>25</h3>motors</td>
    <td align="center" width="206"><h3>~1.4 kg</h3>total weight</td>
    <td align="center" width="206"><h3>8</h3>trained policies</td>
  </tr>
</table>

## What it can do

Click a clip and the simulator opens on that move.

<table align="center">
  <tr>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=kick"><img src="media/kick.webp" width="250" alt="MicroDog kicking an orange ball along"></a><br><b>Kick</b><br><sub>Kicks the ball, then chases it.</sub></td>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=fetch"><img src="media/pick.webp" width="250" alt="MicroDog dips its beak to the floor, picks up a sock and carries it off"></a><br><b>Fetch</b><br><sub>Dips its beak and steals your sock.</sub></td>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=skate"><img src="media/skate.webp" width="250" alt="MicroDog kicking along on roller skates"></a><br><b>Roller skate</b><br><sub>Rolls in front, kicks from behind.</sub></td>
  </tr>
  <tr>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=realduck"><img src="media/realduck.webp" width="250" alt="MicroDog standing up on its back legs like a duck, then coming back down"></a><br><b>Real duck</b><br><sub>Two legs. Ducks have two legs.</sub></td>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=run"><img src="media/run.webp" width="250" alt="MicroDog running"></a><br><b>Run</b><br><sub>Flat out on all four legs.</sub></td>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=walk"><img src="media/walk.webp" width="250" alt="MicroDog walking with four yellow ducklings behind it"></a><br><b>Walk</b><br><sub>Its ducklings follow everywhere.</sub></td>
  </tr>
  <tr>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=waddle"><img src="media/waddle.webp" width="250" alt="MicroDog waddling"></a><br><b>Waddle</b><br><sub>A dog on paper, a duck in the hips.</sub></td>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=bow"><img src="media/bow.webp" width="250" alt="MicroDog doing a play bow with a propeller hat on"></a><br><b>Play bow</b><br><sub>Chest down, tail up: come and play.</sub></td>
    <td valign="top"><a href="https://huggingface.co/spaces/sumanth724/MicroDog?move=cuddle"><img src="media/pet.webp" width="250" alt="Hearts float up while MicroDog is petted"></a><br><b>Cuddle</b><br><sub>Pet its head and it melts.</sub></td>
  </tr>
</table>

<p align="center"><sub>The two ducks joining into a dog is an animation. The rest is filmed in the physics simulator. The floor is hidden and pauses in the sock and duck clips are trimmed.</sub></p>

## Is it real?

**Not yet. It runs in simulation and is yet to be tested on a real robot.** It is designed to be built from two Micro Ducks
and two printed parts. I am still waiting for my Micro Duck to be delivered. If you have two and a 3D printer, start with
[the build guide](body/BUILD.md), and let me know about any issues.

The skills were trained with reinforcement learning on a GPU.

## Help out

Try the simulator, suggest a trick, or build one: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Thank you

MicroDog exists because **[Pollen Robotics](https://www.pollen-robotics.com)** made the Micro Duck and shared its
[training code and models](https://github.com/pollen-robotics/microduck_rl) and
[browser simulator](https://huggingface.co/spaces/pollen-robotics/microduck-simulator). If you like this dog, get the duck.

It runs on [MuJoCo](https://mujoco.org), [mjlab](https://github.com/mujocolab/mjlab),
[rsl_rl](https://github.com/leggedrobotics/rsl_rl) and Rhoban's [BAM](https://github.com/Rhoban/bam) servo model.

This is a free, unofficial fan project. It is not made, endorsed or sold by Pollen Robotics.

## Licence

Code and trained policies: [Apache 2.0](LICENSE). Robot models, printed parts, pictures and videos:
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), because they are adapted from Pollen's models.
Details are in [NOTICE.md](NOTICE.md).
