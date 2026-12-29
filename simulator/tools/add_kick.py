"""Add Micro Duck's ball and the trained kicking policy to a robot folder.

Usage (with the training venv): python tools/add_kick.py ROBOT_DIR kick.pt
The ball is Pollen's own (70 mm, 15 g, hollow). Its floor drag (0.2 m/s2) and bounce are the middle of the ranges used in training.
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from export_robot import policy

out = Path(sys.argv[1]); scene = out / "scene.xml"; xml = scene.read_text()
assert "ball/ball" not in xml, "the ball is already there"
BALL = """    <body name="ball/ball">
      <inertial pos="0 0 0" mass="0.015" diaginertia="1.225e-05 1.225e-05 1.225e-05" />
      <joint name="ball/ball_free" type="free" />
      <geom name="ball/ball" size="0.035" condim="6" priority="2" friction="0.65 0.005 0.001189" solref="0.02 0.45" />
    </body>
  </worldbody>"""
TOUCH = {"left": ["FL_foot_collision", "FL_leg_left_collision"], "right": ["FR_foot_collision", "FR_leg_right_collision"]}
sensors = "".join(f'    <contact name="ball_{g}" geom1="robot/{g}" body2="ball/ball" data="force" reduce="maxforce" />\n' for v in TOUCH.values() for g in v)
xml = xml.replace("  </worldbody>", BALL, 1).replace("  </sensor>", sensors + "  </sensor>", 1); scene.write_text(xml)

policy("kick", sys.argv[2], out)
f = out / "robot.json"; r = json.loads(f.read_text()); w = r["policies"]["walk"]
scale = {j: 0.25 if re.match("F[LR]_hip_yaw", j) else s for j, s in w["scale"].items()}
r["policies"]["kick"] = dict(file="kick.onnx", inputs=[*w["inputs"], "ball", "headingError", "kick"], outputs=w["outputs"], scale=scale)
r["ball"] = dict(body="ball/ball", radius=0.035)
r["kick"] = dict(policy="kick", speed=0.35, touch={k: [f"ball_{g}" for g in v] for k, v in TOUCH.items()})
f.write_text(json.dumps(r, indent=(1 if "\n" in f.read_text() else None)))
