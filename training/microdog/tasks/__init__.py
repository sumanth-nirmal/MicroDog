"""Registers the MicroDog tasks with mjlab's task registry.

MicroDog-Walk        walk + look around on a flat floor (train this first)
MicroDog-Walk-Rough  same, on the Microduck's rough ground (1.5 cm steps, bumps, slopes)
MicroDog-Run         run (fine-tune from a walking checkpoint)
MicroDog-Skate       roller skate on the front feet, kicking with the back legs
MicroDog-Kick        kick a ball along, one front foot after the other
MicroDog-Pick        bow down, take the sock in the beak, stand up holding it
MicroDog-Cute        follow a short clip while balancing. MICRODOG_CUTE = waddle, realduck or bow

They use the recipes of the released policies. To add a skill, see "Train a new skill" in training/README.md.
"""

from mjlab.tasks.registry import list_tasks, register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from microdog.tasks.cute import microdog_cute_env_cfg, microdog_cute_runner_cfg
from microdog.tasks.kick import microdog_kick_env_cfg, microdog_kick_runner_cfg
from microdog.tasks.pick import microdog_pick_env_cfg, microdog_pick_runner_cfg
from microdog.tasks.run import microdog_run_env_cfg, microdog_run_runner_cfg
from microdog.tasks.skate import microdog_skate_runner_cfg, microdog_skate_env_cfg
from microdog.tasks.walk import microdog_ppo_runner_cfg, microdog_walk_env_cfg


def _register(task_id, env_cfg, rl_cfg):
    if task_id not in list_tasks():
        register_mjlab_task(task_id=task_id, env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True), rl_cfg=rl_cfg,
                            runner_cls=VelocityOnPolicyRunner)


def _walk_cfg(play: bool = False, rough: bool = False):
    return microdog_walk_env_cfg(play=play, rough=rough, recipe="air,lat,bal")


def _walk_rough_cfg(play: bool = False):
    return _walk_cfg(play=play, rough=True)


_walk, _walk_rough, _skate = microdog_ppo_runner_cfg(), microdog_ppo_runner_cfg(), microdog_skate_runner_cfg()
_walk.experiment_name, _walk_rough.experiment_name = "microdog_walk", "microdog_walk_rough"
_skate.max_iterations = 2000

_register("MicroDog-Walk", _walk_cfg, _walk)
_register("MicroDog-Walk-Rough", _walk_rough_cfg, _walk_rough)
_register("MicroDog-Run", microdog_run_env_cfg, microdog_run_runner_cfg())
_register("MicroDog-Skate", microdog_skate_env_cfg, _skate)
_register("MicroDog-Pick", microdog_pick_env_cfg, microdog_pick_runner_cfg())
_register("MicroDog-Kick", microdog_kick_env_cfg, microdog_kick_runner_cfg())
_register("MicroDog-Cute", microdog_cute_env_cfg, microdog_cute_runner_cfg())
