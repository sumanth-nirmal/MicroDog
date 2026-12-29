"""Physics + physical-limits checks for MicroDog, with Pollen's BAM XL330 model on CPU.

    microduck_rl/.venv/bin/python -m microdog.robot.check [--no-ankle] [--vin 7.4]

1. Mass budget, CoM vs the feet.
2. Phantom self-contacts (robot in the air) at stand and crouch.
3. Stand: hold the stand pose 3 s from noisy joints; tilt, sag, servo load.
4. Hop: crouch, then command full leg extension at once; is the robot airborne,
   how high, how long. Open-loop, so it is a lower bound on what RL can do.
5. Pick-up reach: can the beak touch the floor in front of the front feet while
   the robot stays balanced (front legs crouched, neck + head pitched down).
"""

from __future__ import annotations

import argparse
import sys

import mujoco
import numpy as np

from microdog.robot.build import DUCK_DIR, LEG_ORDER, xml_paths
from microdog.robot.poses import foot_bottom_z, pose_error, solve_pose

sys.path.insert(0, str(DUCK_DIR.parents[3] / "scripts"))
import infer_policy as ip  # noqa: E402  (Pollen's CPU BAM rehearsal helpers)

METAL_GEAR = ((r"(FL|FR|RL|RR)_(hip_pitch|knee)|neck_pitch", "xl330m288t-MG"),)
DT = 0.005
STAND_H = {True: 0.10, False: 0.09}
CROUCH_H = {True: 0.08, False: 0.075}


def load(ankle: bool, vin: float):
    _, scene = xml_paths(ankle)
    bam = ip.load_bam_model(kp_fw=200.0, vin=vin, max_current=None)
    m, d, ctrl, names = ip.load_mujoco_with_bam(str(scene), bam, DT, vin_drop_gain=0.1, vin_min=6.0,
                                                per_joint_motors=METAL_GEAR)
    act_q = np.array([m.jnt_qposadr[m.actuator_trnid[m.actuator(n).id, 0]] for n in names])
    return m, d, ctrl, names, act_q


def tilt_deg(d, body=1):
    return float(np.degrees(np.arccos(np.clip(d.xmat[body].reshape(3, 3)[2, 2], -1, 1))))


def run(m, d, ctrl, act_q, q_target, seconds, log=None):
    ctrl.q_target[:] = q_target[act_q]
    peak = np.zeros(len(act_q))
    for _ in range(int(seconds / DT)):
        ctrl.update()
        mujoco.mj_step(m, d)
        peak = np.maximum(peak, np.abs(d.ctrl))
        if log is not None:
            log(d)
    return peak


def feet_on_ground(m, d):
    return sum(foot_bottom_z(m, d, leg) < 0.002 for leg in LEG_ORDER)


def stall_torque(ctrl, vin):
    mdl = ctrl.model
    kt, R = np.asarray(mdl.kt.value), np.asarray(mdl.R.value)
    stall = vin * kt / R
    lim = getattr(mdl, "current_limit", None)
    if lim is not None:
        stall = np.minimum(stall, kt * np.asarray(lim.value))
    return np.broadcast_to(stall, (len(ctrl.q_target),))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ankle", action="store_true")
    ap.add_argument("--vin", type=float, default=7.4)
    ap.add_argument("--current-limit", type=float, default=1.0,
                    help="metal-gear servos' supply current limit, A (Pollen firmware: 1.0, XL330 max: 1.75)")
    ap.add_argument("--only", default="12345")
    a = ap.parse_args()
    ankle = not a.no_ankle
    m, d, ctrl, names, act_q = load(ankle, a.vin)
    lim = np.array(ctrl.model.current_limit.value, dtype=float)
    lim[lim < 100] = a.current_limit
    ctrl.model.current_limit.value = lim
    torso = m.body("torso").id
    stand = solve_pose(m, STAND_H[ankle], ankle=ankle)
    crouch = solve_pose(m, CROUCH_H[ankle], ankle=ankle)
    stall = stall_torque(ctrl, a.vin)
    print(f"=== MicroDog ({'legs + soles' if ankle else 'legs + ball feet'}), "
          f"{m.nu} servos, battery {a.vin} V, metal-gear current limit {a.current_limit} A")

    # 1. mass budget
    print(f"\n[1] total mass {m.body_subtreemass[torso]:.3f} kg")
    groups = {"chassis + battery + electronics": [torso]}
    for leg in LEG_ORDER:
        groups.setdefault("4 legs", []).append(m.body(f"{leg}_{'yaw2roll' if leg in ('FL', 'RL') else 'yaw2roll_2'}").id)
    groups["head + neck"] = [m.body("head_cable_guide").id]
    for k, ids in groups.items():
        print(f"    {k:32s} {sum(m.body_mass[i] if k.startswith('chassis') else m.body_subtreemass[i] for i in ids):.3f} kg")
    d.qpos[:] = stand
    mujoco.mj_forward(m, d)
    com = d.subtree_com[torso]
    fx = [d.site(f"{leg}_foot").xpos[0] for leg in LEG_ORDER]
    print(f"    stand: torso z {STAND_H[ankle]:.3f} m, feet x {min(fx):+.3f}..{max(fx):+.3f}, "
          f"CoM x {com[0]:+.4f} z {com[2]:.3f} (CoM {1000 * (com[0] - np.mean(fx)):+.0f} mm from feet centre)")
    w = m.body_subtreemass[torso] * 9.81
    print(f"    weight {w:.1f} N -> {w / 4:.2f} N per foot; servos {len(names)} x XL330")

    # 2. phantom contacts
    for label, q in (("stand", stand), ("crouch", crouch)):
        d.qpos[:] = q
        d.qpos[2] += 0.3
        mujoco.mj_forward(m, d)
        pairs = {tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)))
                 for c in d.contact[: d.ncon]}
        print(f"\n[2] self-contacts in the air at {label}: {sorted(pairs) or 'none'}")

    # 3. stand
    rng = np.random.default_rng(0)
    print("\n[3] stand test (3 s hold, servo load = peak |torque| / stall torque)")
    worst = 0
    for trial in range(5):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = stand
        d.qpos[2] += 0.005
        if trial:
            d.qpos[7:] += rng.uniform(-0.05, 0.05, m.nq - 7)
        mujoco.mj_forward(m, d)
        ctrl.reset(d.qpos)
        run(m, d, ctrl, act_q, stand, 1.0)
        peak = run(m, d, ctrl, act_q, stand, 2.0)  # steady-state load after settling
        frac = peak / stall
        j = int(np.argmax(frac))
        worst = max(worst, frac.max())
        print(f"    trial {trial}: torso z {d.qpos[2]:.4f} m, tilt {tilt_deg(d, torso):.2f} deg, "
              f"feet down {feet_on_ground(m, d)}/4, max servo load {100 * frac[j]:.0f}% ({names[j]})")
    print(f"    -> holding the stand costs {100 * worst:.0f}% of stall torque at worst")

    # 4. hop
    print("\n[4] open-loop hop: crouch 1.5 s, then all legs to full extension at once")
    leg_ids = [i for i, n in enumerate(names) if n[:2] in LEG_ORDER]
    ext_pose = solve_pose(m, 0.125 if ankle else 0.115, ankle=ankle)
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    ext = crouch.copy()  # aim 3x past full extension so every leg servo pushes flat out
    ext[7:] = np.clip(crouch[7:] + 3 * (ext_pose[7:] - crouch[7:]), lo, hi)
    results = []
    for label, target in (("extend", ext),):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = crouch
        d.qpos[2] += 0.003
        mujoco.mj_forward(m, d)
        ctrl.reset(d.qpos)
        run(m, d, ctrl, act_q, crouch, 1.5)
        z0 = d.qpos[2]
        stats = {"zmax": z0, "air": 0.0, "clear": 0.0, "peak": np.zeros(len(names)), "vz": 0.0}

        def log(dd):
            stats["zmax"] = max(stats["zmax"], dd.qpos[2])
            stats["vz"] = max(stats["vz"], dd.qvel[2])
            if feet_on_ground(m, dd) == 0:
                stats["air"] += DT
                stats["clear"] = max(stats["clear"], min(foot_bottom_z(m, dd, leg) for leg in LEG_ORDER))

        stats["peak"] = run(m, d, ctrl, act_q, target, 0.6, log)
        results.append(stats)
        print(f"    torso rise {1000 * (stats['zmax'] - z0):.0f} mm, take-off speed {stats['vz']:.2f} m/s, "
              f"all-feet airborne {1000 * stats['air']:.0f} ms, max foot clearance {1000 * stats['clear']:.1f} mm, "
              f"landing tilt {tilt_deg(d, torso):.1f} deg")
        sat = [names[i] for i in leg_ids if stats["peak"][i] > 0.95 * stall[i]]
        print(f"    servos at their torque limit during push-off: {len(sat)}/{len(leg_ids)}")

    # 5. pick-up reach
    print("\n[5] pick-up reach: body bowed nose-down (feet flat), neck/head pitched down")
    best = None
    jp = {n: m.jnt_qposadr[m.joint(n).id] for n in ("neck_pitch", "head_pitch")}
    rng_n = m.jnt_range[m.joint("neck_pitch").id]
    rng_h = m.jnt_range[m.joint("head_pitch").id]
    for pitch in np.radians(np.arange(0, 36, 3)):
        for h in np.arange(0.075, 0.121, 0.005):
            q = solve_pose(m, h, ankle=ankle, pitch=pitch)
            if pose_error(m, q, ankle) > 0.001:
                continue  # legs cannot reach the floor flat-footed in this posture
            for npitch in np.linspace(*rng_n, 25):
                for hpitch in np.linspace(*rng_h, 25):
                    q[jp["neck_pitch"]], q[jp["head_pitch"]] = npitch, hpitch
                    d.qpos[:] = q
                    mujoco.mj_kinematics(m, d)
                    tip = d.site("mouth_tip").xpos.copy()
                    fx_front = max(d.site(f"{leg}_foot").xpos[0] for leg in ("FL", "FR"))
                    if tip[0] < fx_front + 0.01:
                        continue
                    if best is None or tip[2] < best[0]:
                        best = (tip[2], q.copy(), (h, np.degrees(pitch)), npitch, hpitch)
    print(f"    kinematic best: beak tip {1000 * best[0]:.0f} mm above the floor")
    _, q, front_h, npitch, hpitch = best
    mujoco.mj_resetData(m, d)
    d.qpos[:] = stand
    mujoco.mj_forward(m, d)
    ctrl.reset(d.qpos)
    run(m, d, ctrl, act_q, stand, 0.5)
    # move there slowly (2 s linear blend), then hold 2 s
    for s in np.linspace(0, 1, 40):  # noqa
        run(m, d, ctrl, act_q, (1 - s) * stand + s * q, 0.05)
    run(m, d, ctrl, act_q, q, 2.0)
    tip = d.site("mouth_tip").xpos
    fx_front = max(d.site(f"{leg}_foot").xpos[0] for leg in ("FL", "FR"))
    print(f"    torso height {front_h[0]:.3f} m, bowed {front_h[1]:.0f} deg, neck_pitch {npitch:+.2f}, head_pitch {hpitch:+.2f} rad")
    print(f"    after 2 s hold: beak tip z {1000 * tip[2]:.0f} mm, {1000 * (tip[0] - fx_front):.0f} mm ahead of the "
          f"front feet, body pitch {tilt_deg(d, torso):.1f} deg, feet down {feet_on_ground(m, d)}/4")
    jaw_len = 0.045
    gap = jaw_len * np.sin(m.jnt_range[m.joint("mouth").id][1] - m.jnt_range[m.joint("mouth").id][0])
    mouth_i = names.index("mouth")
    print(f"    beak: opens ~{1000 * gap:.0f} mm at the tip, squeeze ~{stall[mouth_i] / jaw_len:.0f} N at the tip "
          f"(stall {stall[mouth_i]:.2f} N m over ~{1000 * jaw_len:.0f} mm)")


if __name__ == "__main__":
    main()
