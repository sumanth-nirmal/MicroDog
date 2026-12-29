"""Command-tracking test: drive the trained policy at fixed commands and measure
the speed it really achieves (body frame), under the training physics (BAM
servos, domain randomization on, no pushes, no obs noise).

    microduck_rl/.venv/bin/python -m microdog.eval_walk --checkpoint <model_N.pt>
"""
import argparse

import torch

TESTS = [  # (name, vx m/s, vy m/s, wz rad/s)
    ("stand still", 0.0, 0.0, 0.0),
    ("forward slow", 0.2, 0.0, 0.0),
    ("forward fast", 0.4, 0.0, 0.0),
    ("run 0.6", 0.6, 0.0, 0.0),
    ("run 0.7", 0.7, 0.0, 0.0),
    ("run 1.0", 1.0, 0.0, 0.0),
    ("run 1.2", 1.2, 0.0, 0.0),
    ("backward", -0.3, 0.0, 0.0),
    ("sideways left", 0.0, 0.2, 0.0),
    ("turn in place", 0.0, 0.0, 1.0),
    ("walk + turn", 0.3, 0.0, 0.6),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--task", default="MicroDog-Walk", help="MicroDog-Walk or MicroDog-Run")
    ap.add_argument("--max-vx", type=float, default=None,
                    help="skip tests faster than this (default: 0.45 for walking, all for Run tasks)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    import mjlab.tasks  # noqa: F401
    import microdog.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from microdog.tasks.walk import microdog_walk_env_cfg

    from microdog.sim2real_check import Monitor, harden

    run = a.task == "MicroDog-Run"
    # real-world conditions ON (noise, lag, IMU error, pushes, random physics, BAM servos)
    if run:  # the run task has its own cfg (forward-only commands, progress reward)
        from microdog.tasks.run import microdog_run_env_cfg

        cfg = harden(microdog_run_env_cfg(play=True), microdog_run_env_cfg())
    else:
        cfg = harden(microdog_walk_env_cfg(play=True), microdog_walk_env_cfg())
    cfg.scene.num_envs = a.num_envs
    cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
    cfg.commands["twist"].rel_standing_envs = 0.0
    cfg.commands["twist"].rel_turn_in_place_envs = 0.0
    env = ManagerBasedRlEnv(cfg, device=a.device)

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
    steps, warm = int(a.seconds * 50), 100  # 50 Hz; ignore the first 2 s
    print(f"{'test':14s} {'command vx vy wz':>20s}   {'achieved vx vy wz':>22s}   falls")
    max_vx = a.max_vx if a.max_vx is not None else (99.0 if run else 0.45)
    tests = [t for t in TESTS if abs(t[1]) <= max_vx]
    if run:  # trained on forward commands only (0.3-1.4 m/s): judge it there
        tests = [t for t in tests if t[1] >= 0.3 and t[2] == 0 and t[3] == 0]
    for name, vx, vy, wz in tests:
        obs, _ = env.reset()
        cmd = torch.tensor([vx, vy, wz], device=a.device)
        acc, n, falls = torch.zeros(3, device=a.device), 0, 0
        for i in range(steps):
            twist.vel_command_b[:] = cmd
            twist.is_standing_env[:] = False
            with torch.no_grad():
                act = policy(obs["actor"])
                obs, _, term, _, _ = env.step(act)
                mon.step(act, term)
            falls += int(term.sum())
            if i >= warm:
                v = robot.data.root_link_lin_vel_b
                acc += torch.stack([v[:, 0].mean(), v[:, 1].mean(), robot.data.root_link_ang_vel_b[:, 2].mean()])
                n += 1
        got = (acc / n).tolist()
        print(f"{name:14s} {vx:6.2f} {vy:6.2f} {wz:6.2f}   {got[0]:7.3f} {got[1]:7.3f} {got[2]:7.3f}   {falls}")
    mon.report(cfg, "sim-to-real check, all commands")
    env.close()


if __name__ == "__main__":
    main()
