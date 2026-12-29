"""Coat-touch lookup table for training (the thigh has no reliable collision geom, see quackhound notes).

The thigh (upper_leg) pose depends only on hip_yaw, hip_roll, hip_pitch. For each leg we sample a grid over those
three joints, ask the exact mesh check (coat_check.coat_hits) whether the thigh touches the printed coat, and store
the result, dilated by one cell as a safety margin. Training looks the current joints up (nearest cell): cheap on GPU.
    python -m microdog.robot.coat_table      # writes microdog/robot/coat_table.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("coat_table.npz")
LEGS = ("FL", "FR", "RL", "RR")
N = (9, 17, 41)  # yaw, roll, pitch


def build():
    import mujoco
    from scipy.ndimage import binary_dilation

    from microdog.robot.build import build_spec
    from microdog.robot.coat_check import coat_hits

    m = build_spec().compile()
    d = mujoco.MjData(m)
    out = {}
    for leg in LEGS:
        js = [m.joint(f"{leg}_{j}") for j in ("hip_yaw", "hip_roll", "hip_pitch")]
        axes = [np.linspace(j.range[0], j.range[1], n) for j, n in zip(js, N)]
        thigh = next(b for b in (m.body(i).name for i in range(m.nbody)) if b.startswith(f"{leg}_upper_leg"))
        T = np.zeros(N, bool)
        for a, y in enumerate(axes[0]):
            for b, r in enumerate(axes[1]):
                for c, p in enumerate(axes[2]):
                    d.qpos[:] = m.qpos0
                    for j, v in zip(js, (y, r, p)):
                        d.qpos[m.jnt_qposadr[j.id]] = v
                    mujoco.mj_kinematics(m, d)
                    T[a, b, c] = thigh in coat_hits(m, d)
        out[leg] = binary_dilation(T)
        out[leg + "_lo"] = np.array([ax[0] for ax in axes])
        out[leg + "_hi"] = np.array([ax[-1] for ax in axes])
        print(leg, "touching cells", int(T.sum()), "of", T.size, "-> with margin", int(out[leg].sum()), flush=True)
    np.savez(OUT, **out)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
