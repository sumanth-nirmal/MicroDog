"""Open MicroDog in the MuJoCo viewer, standing (servos hold the STAND pose).

    microduck_rl/.venv/bin/python -m microdog.view [--key STAND|CROUCH|BOW] [--paused]

Viewer tips: left panel Simulation -> Key -> Load key switches pose; right panel
Control sliders move each servo; Rendering -> geom group 3 shows collision shapes;
double-click a part then Ctrl + right-drag to push it.
"""
import argparse

import mujoco
import mujoco.viewer

from microdog.robot.build import HERE

ap = argparse.ArgumentParser()
ap.add_argument("--key", default="STAND")
ap.add_argument("--paused", action="store_true")
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(str(HERE / "scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key(a.key).id)
mujoco.viewer.launch(m, d)
