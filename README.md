<div align="center">

# MicroDog

**The dog that thinks it's a duck.**

<img src="media/hero.webp" width="540" alt="One robot duck loses its head, two ducks snap together and get a coat, and the robot dog they become stands up on its back legs like a duck">

### [▶ Drive it in your browser](https://huggingface.co/spaces/sumanth724/MicroDog)

Free. Nothing to install, no account.

[Simulator](simulator) · [Policies](policies) · [Training](training) · [Build guide](body/BUILD.md)

</div>

I was waiting for my [Micro Duck](https://github.com/pollen-robotics/microduck) to arrive. While waiting, I
joined two of them together in simulation. One head, four legs, 25 motors, and a deep belief that it is a duck.

<table align="center">
  <tr>
    <td align="center"><img src="media/kick.webp" width="240" alt="MicroDog kicking an orange ball along"><br><b>Plays ball</b></td>
    <td align="center"><img src="media/pick.webp" width="240" alt="MicroDog picks up a sock and puts it down"><br><b>Fetches socks</b></td>
    <td align="center"><img src="media/skate.webp" width="240" alt="MicroDog kicking along on roller skates"><br><b>Roller skates</b></td>
  </tr>
  <tr>
    <td align="center"><img src="media/walk.webp" width="240" alt="MicroDog walking with four yellow ducklings behind it"><br><b>Walks its ducklings</b></td>
    <td align="center"><img src="media/waddle.webp" width="240" alt="MicroDog waddling"><br><b>Waddles</b></td>
    <td align="center"><img src="media/run.webp" width="240" alt="MicroDog running"><br><b>Runs</b></td>
  </tr>
  <tr>
    <td align="center"><img src="media/realduck.webp" width="240" alt="MicroDog standing up on its back legs like a real duck"><br><b>Is a real duck</b></td>
    <td align="center"><img src="media/bow.webp" width="240" alt="MicroDog doing a play bow with a propeller hat on"><br><b>Play bows</b></td>
    <td align="center"><img src="media/pet.webp" width="240" alt="Hearts float up while MicroDog is petted"><br><b>Needs cuddles</b></td>
  </tr>
</table>

<p align="center"><sub>The two ducks joining into a dog is an animation. The rest is filmed in the physics simulator. The sock clip is trimmed.</sub></p>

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
