"""Turn moves into the small JSON files the simulator plays (one row per 20 ms control step).

  bow.json    the clip the play bow policy was trained to follow (from tools/export_env.py's dump)
  sit.json    stand -> sit, scripted: body path solved by inverse kinematics, held by the simulated servos
  nap.json    stand -> lying down with the head on the floor, scripted the same way

Usage (from the training folder): python make_moves.py EXP_BOW.json OUT_DIR
"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
from microdog.robot.build import HEAD_HOME, SIT, STAND_H, build_spec
from microdog.robot.poses import pose_error, solve_pose

m = build_spec(True, open_mouth=True).compile(); names = [m.joint(j).name for j in range(1, m.njnt)]; adr = [m.jnt_qposadr[j] for j in range(1, m.njnt)]
ease = lambda u: .5 - .5 * np.cos(np.pi * u)
r = lambda a: np.round(np.asarray(a, float), 4).tolist()


def path(height, pitch, head, seconds):
    n = int(seconds * 50); Q = []; worst = 0
    for i in range(0, n + 1, 5):
        u = ease(i / n); q = solve_pose(m, STAND_H[True] + (height - STAND_H[True]) * u, ankle=True, pitch=np.radians(pitch) * u,
                                        head={k: v + (head.get(k, v) - v) * u for k, v in HEAD_HOME.items()})
        worst = max(worst, pose_error(m, q)); Q.append(q)
    Q = np.array(Q); T = np.arange(0, n + 1, 5); X = np.stack([np.interp(np.arange(n + 1), T, Q[:, a]) for a in adr], 1)
    d = mujoco.MjData(m); d.qpos[:] = Q[-1]; mujoco.mj_forward(m, d)
    hits = {tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))) for c in d.contact[:d.ncon] if c.dist < -1e-3}
    print(f"height {height} pitch {pitch}: foot error {1000 * worst:.1f} mm, fastest joint {np.abs(np.diff(X, axis=0)).max() * 50:.1f} rad/s, touching {hits}")
    return X


if __name__ == "__main__":
    out = Path(sys.argv[2]); c = json.load(open(sys.argv[1]))["clip_table"]; info = json.load(open(sys.argv[1]))["joints"]; assert info == names, (info, names)
    (out / "bow.json").write_text(json.dumps(dict(joints=r(c["J"]), gravity=r(c["G"]), motion=r(c["V"]))))
    (out / "sit.json").write_text(json.dumps(dict(joints=r(path(*SIT[True], {}, 0.9)))))
    (out / "nap.json").write_text(json.dumps(dict(joints=r(path(.086, 4, {"neck_pitch": -1.0, "head_pitch": .75}, 1.6)))))
