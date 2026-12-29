"""Skate test: the trained policy under real-world conditions (sim-to-real gate), per forward-speed command.

Per command (all envs, 8 s, first 2 s ignored):
  achieved vx / wz   body-frame forward speed and turn rate
  wheels m/s         wheel spin x tire radius (rolling speed; >> vx means skidding wheels, << vx means sliding skates)
  rear up %          both rear feet off the floor (gliding)
  skates %           both skates on the floor
  falls              terminations

    microduck_rl/.venv/bin/python -m microdog.eval_skate --checkpoint <model_N.pt> [--video out.mp4] [--device cpu]
"""
import argparse

import torch

TESTS = [("stand", 0.0, 0.0), ("0.4", 0.4, 0.0), ("0.7", 0.7, 0.0), ("1.0", 1.0, 0.0), ("0.4 left", 0.4, 0.3), ("0.4 right", 0.4, -0.3),
         ("0.7 left", 0.7, 0.5), ("0.7 right", 0.7, -0.5), ("1.0 left", 1.0, 0.4), ("1.0 right", 1.0, -0.4)]
VIDEO_TESTS = ("0.7 left", "0.7 right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--video", default="", help="mp4: env 0 at 0.3 m/s")
    ap.add_argument("--widen-limits", type=float, default=0.0,
                    help="rad added to every leg joint's range: does the pose rely on resting on the hard stops?")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--wheel-drag", type=float, default=0.001, help="bearing frictionloss N.m (eval: U(x/2, x))")
    a = ap.parse_args()

    import mjlab.tasks  # noqa: F401
    import microdog.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from microdog.sim2real_check import Monitor, harden
    from microdog.tasks.skate import WHEEL_RADIUS, microdog_skate_env_cfg as mk

    cfg = harden(mk(play=True), mk())
    cfg.scene.num_envs = a.num_envs
    # v15: play cfgs keep the wheel-drag DR at its stage-0 value (0 = frictionless bearings: one shove coasts for
    # seconds, skate_v14 "passed" speed without kicking). Judge with the trained bearing drag.
    if "wheel_friction" in cfg.events:
        cfg.events["wheel_friction"].params["ranges"] = (a.wheel_drag * 0.5, a.wheel_drag)
    cfg.episode_length_s = 1e6
    cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
    cfg.commands["twist"].rel_standing_envs = 0.0
    if a.video:  # side view: every robot starts facing +x (the camera's azimuth is in the world frame)
        cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
    cfg.viewer.height, cfg.viewer.width = 480, 640
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 0.7, -10.0, 90.0
    env = ManagerBasedRlEnv(cfg, device=a.device, render_mode="rgb_array" if a.video else None)
    if a.widen_limits:
        r0 = env.scene["robot"]
        _, names = r0.find_joints(r"^(FL|FR|RL|RR)_(hip_roll|hip_pitch|knee|ankle)$")
        jid = torch.tensor([env.sim.mj_model.joint(f"robot/{n}").id for n in names], device=env.device)
        rng = env.sim.model.jnt_range
        rng[..., jid, 0] -= a.widen_limits
        rng[..., jid, 1] += a.widen_limits
        print("widened leg joint ranges by", a.widen_limits, "rad:", rng[0, jid].tolist()[:3])
    sd = torch.load(a.checkpoint, map_location=a.device, weights_only=False)["actor_state_dict"]
    mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
    layers = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]

    def policy(obs):
        x = (obs - mean) / (std + 1e-2)
        for j, (w, b) in enumerate(layers):
            x = x @ w.T + b
            if j < 3:
                x = torch.nn.functional.elu(x)
        return x

    mon = Monitor(env)
    twist = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    wheel_ids, _ = robot.find_joints(r".*_passive_wheel_.*")
    feet, tires = env.scene["feet_ground_contact"], env.scene["tire_contact"]
    steps, warm = int(a.seconds * 50), 100
    frames = []
    print(f"{'test':12s} {'cmd vx':>6s} {'cmd wz':>6s} {'vx':>6s} {'wz':>6s} {'wheels':>6s} {'rear up':>7s} {'skates':>6s} {'kicks/s':>7s} {'falls':>5s}")
    GATE = []
    for name, vx, wz in TESTS:
        obs, _ = env.reset()
        cmd = torch.tensor([vx, 0.0, wz], device=a.device)
        acc, n, falls = torch.zeros(5, device=a.device), 0, 0
        prev = torch.zeros(a.num_envs, dtype=torch.bool, device=a.device); touchdowns = 0
        prev2 = None; td_leg = None; kn_max = 0.0; kn_over = 0.0; kn_stop = 0.0; kn_sag = 0.0; kn_n = 0
        kn_ids, _ = robot.find_joints(r"^(FL|FR)_knee$")
        for i in range(steps):
            twist.vel_command_b[:] = cmd
            twist.is_standing_env[:] = vx == 0 and wz == 0
            with torch.no_grad():
                act = policy(obs["actor"])
                obs, _, term, _, _ = env.step(act)
                mon.step(act, term)
            falls += int(term.sum())
            if a.video and name in VIDEO_TESTS and i % 2 == 0:
                frames.append(env.render())
            if i >= warm:
                fd = feet.data.found.reshape(a.num_envs, -1)
                down = (fd > 0).any(1); touchdowns += int((down & ~prev).sum()); prev = down
                d2 = fd > 0
                if prev2 is None: prev2 = d2.clone(); td_leg = torch.zeros(d2.shape[1], device=a.device)
                td_leg += (d2 & ~prev2).float().sum(0); prev2 = d2
                td = (tires.data.found.reshape(a.num_envs, 2, -1) > 0).any(-1)
                acc += torch.stack([robot.data.root_link_lin_vel_b[:, 0].mean(), robot.data.root_link_ang_vel_b[:, 2].mean(),
                                    WHEEL_RADIUS * robot.data.joint_vel[:, wheel_ids].mean(),
                                    (fd == 0).all(1).float().mean(), td.all(1).float().mean()])
                n += 1
                kq = robot.data.joint_pos[:, kn_ids].abs(); kn_max = max(kn_max, float(kq.max())); kn_over += float((kq > 2.0).float().mean()); kn_stop += float((kq > 2.06).float().mean()); kn_sag += float((kq > 1.65).float().mean()); kn_n += 1
        g = (acc / n).tolist()
        print(f"{name:12s} {vx:6.2f} {wz:6.2f} {g[0]:6.3f} {g[1]:6.2f} {g[2]:6.3f} {100*g[3]:6.0f}% {100*g[4]:5.0f}% {touchdowns/(a.num_envs*n*env.step_dt):7.2f} {falls:5d}  per-leg(RL,RR) kicks/s " + " ".join(f"{v:.2f}" for v in (td_leg/(a.num_envs*n*env.step_dt)).tolist()) + f" | front knee max {kn_max:.2f} rad, >2.0 rad {100*kn_over/max(kn_n,1):.1f}%, on sim stop {100*kn_stop/max(kn_n,1):.2f}%, sag >1.65 {100*kn_sag/max(kn_n,1):.2f}%",
              flush=True)
        GATE.append((name, vx, g[0], 100 * kn_sag / max(kn_n, 1), falls, wz, g[1]))
    mon.report(cfg, "sim-to-real check, all commands")
    ok_all = True
    for name, vx, v, sag, falls, wzc, wza in GATE:
        ok_v = vx == 0 or (abs(v - vx) <= 0.15 * vx and (vx < 1.0 or v >= 0.85)); ok_k = sag < 1.0
        ok_w = abs(wza) <= 0.05 if abs(wzc) < 1e-6 else 0.85 <= wza / wzc <= 1.15  # straight must hold heading
        print(f"  {'PASS' if ok_w else 'FAIL'}  turn {name:9s} {wza:+.3f} rad/s (cmd {wzc:+.2f}, 85-115%)")
        ok_all &= ok_v and ok_k and falls == 0 and ok_w
        print(f"  {'PASS' if ok_v else 'FAIL'}  speed {name:6s} {v:.3f} (cmd {vx:.2f}, within 15%{', >= 0.85' if vx >= 1.0 else ''})   "
              f"{'PASS' if ok_k else 'FAIL'}  front knee > 1.65 rad {sag:.2f}% (limit 1)   falls {falls}")
    print("  => SPEED/KNEE GATE", "PASS" if ok_all else "FAIL")
    if a.video:
        import imageio

        imageio.mimsave(a.video, frames, fps=25)
        print("video:", a.video)


if __name__ == "__main__":
    main()
