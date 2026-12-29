"""Pick test: the trained policy under real-world conditions (sim-to-real gate), per sock-placement stage.

Per stage, every env runs one full move (PERIOD 5 s):
  bite      sock between the pads when the beak shuts (phase CLOSE_PHASE[1])
  lifted    held off the floor at the end of the lift (phase LIFT_DONE)
  kept      still held at the end of the move (phase 1.0)
  lift cm   sock height at the end of the lift (held envs)
  shove cm  how far the sock moved BEFORE the bite (pushing it with the beak)
  falls     terminations

    microduck_rl/.venv/bin/python -m microdog.eval_pick --checkpoint <model_N.pt> [--video out.mp4] [--device cpu]
    microduck_rl/.venv/bin/python -m microdog.eval_pick --motion --num-envs 8 [--checkpoint <model_N.pt>]
"""
import argparse
import math

import mujoco
import numpy as np
import torch

MOTION_LIMITS = {"foot_tilt_deg_max": 12.0, "foot_lifted_pct": 3.0, "body_roll_deg_max": 8.0, "body_yaw_deg_max": 10.0,
          "feet_moved_cm_max": 1.5, "com_margin_cm_min": 0.8}


class MotionMonitor:
    """Feed every step of a move; report() prints PASS/FAIL per limit (95th percentile over robots of each robot's worst moment)."""

    def __init__(self, env, com_envs: int = 8):
        self.env, self.rows, self.q, self.n = env, [], [], com_envs

    def step(self):
        import microdog.tasks.pick as P
        e, f = self.env, P._p(self.env)
        _, r, y = P.body_attitude(e)
        up = (e.scene["feet_ground_contact"].data.found <= 0).float().view(e.num_envs, -1).mean(1)
        mv = torch.norm(f.robot.data.site_pos_w[:, f.foot_ids, :2] - f.feet0, dim=2).amax(1)
        ph = f.phase()
        self.rows.append(torch.stack([torch.rad2deg(P.foot_tilt(e).amax(1)), 100 * up, torch.rad2deg(r.abs()), torch.rad2deg(y.abs()), 100 * mv, ph], 1).cpu())
        self.q.append(e.sim.data.qpos[: self.n].cpu().numpy().copy())

    def com_margin(self):
        """cm of the CoM inside the soles' outline, front/rear, per (step, env); the worst moment per env."""
        m = self.env.sim.mj_model; d = mujoco.MjData(m); out = []
        tor = m.body("robot/torso").id
        geo = {l: m.geom(f"robot/{l}_foot_collision").id for l in ("FL", "FR", "RL", "RR")}
        for q in self.q[::5]:
            row = []
            for x in q:
                d.qpos[:] = x; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                R = d.xmat[tor].reshape(3, 3); h = np.array([R[0, 0], R[1, 0]]); h /= np.linalg.norm(h); hi, lo = [], []
                for g in geo.values():
                    i = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                    s = v[v[:, 2] < v[:, 2].min() + .002][:, :2] @ h; hi.append(s.max()); lo.append(s.min())
                c = d.subtree_com[tor][:2] @ h; row.append(100 * min(max(hi) - c, c - min(lo)))
            out.append(row)
        return np.array(out).min(0)

    def report(self, skip: int = 10) -> bool:
        A = torch.stack(self.rows[skip:]); q95 = lambda x: float(torch.quantile(x, 0.95))
        got = {"foot_tilt_deg_max": q95(A[..., 0].amax(0)), "foot_lifted_pct": float(A[..., 1].mean()), "body_roll_deg_max": q95(A[..., 2].amax(0)),
               "body_yaw_deg_max": q95(A[..., 3].amax(0)), "feet_moved_cm_max": q95(A[..., 4].amax(0)), "com_margin_cm_min": float(np.min(self.com_margin()))}
        ok = True
        print("== clean-motion check (worst moment per robot, 95th percentile) ==")
        for k, v in got.items():
            p = v >= MOTION_LIMITS[k] if k.endswith("_min") else v <= MOTION_LIMITS[k]; ok &= p
            print(f"  {'PASS' if p else 'FAIL'}  {k:22s} {v:7.2f} (limit {MOTION_LIMITS[k]})")
        print("  => MOTION", "PASS" if ok else "FAIL", flush=True)
        return ok


def motion_only(a):
    """One move in detail: where the pads and the body are at each phase, the motion gate and the reward sums."""
    stage = int(a.stages.split(",")[0]) if a.stages else 0
    import mjlab.tasks, microdog.tasks  # noqa
    from mjlab.envs import ManagerBasedRlEnv
    import microdog.tasks.pick as P
    cfg = P.microdog_pick_env_cfg(play=True); cfg.scene.num_envs = a.num_envs; cfg.events.pop("push_robot", None); cfg.episode_length_s = 1e6
    env = ManagerBasedRlEnv(cfg, device=a.device); f = P._p(env); f.noise, f.yaw_noise = P.PLACE_STAGES[stage][1:]
    f.scaffold_k = 0.0 if a.checkpoint else 1.0  # 1 = play the scripted move
    act = lambda o: torch.zeros(a.num_envs, env.action_manager.total_action_dim, device=a.device)
    if a.checkpoint:
        sd = torch.load(a.checkpoint, map_location=a.device, weights_only=False)["actor_state_dict"]; mu, sg = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
        L = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
        def act(o):
            x = (o - mu) / (sg + 1e-2)
            for j, (w, b) in enumerate(L):
                x = x @ w.T + b
                if j < 3: x = torch.nn.functional.elu(x)
            return x
    torch.manual_seed(0); obs, _ = env.reset(); mon = MotionMonitor(env, a.num_envs); fell = torch.zeros(a.num_envs, dtype=torch.bool, device=a.device)
    S = int(P.PERIOD / env.step_dt); tot = {}
    for k in range(S):
        with torch.no_grad(): obs, _, term, _, _ = env.step(act(obs["actor"]))
        fell |= term.bool(); mon.step()
        for n, v in zip(env.reward_manager.active_terms, env.reward_manager._step_reward.mean(0).tolist()): tot[n] = tot.get(n, 0) + v * env.step_dt
        if k in (int(P.ARRIVE_PHASE * S), int(P.CLOSE_PHASE[0] * S) - 1, int(P.CLOSE_PHASE[1] * S) + 2, int(P.LIFT_DONE_PHASE * S), S - 1):
            dd, z = f.in_beak(); g = f.grab_point() - f.pads(); p, r, y = P.body_attitude(env)
            print(f"phase {k/S:.2f}: pads->sock cm x {100*g[:,0].abs().mean():.1f} y {100*g[:,1].abs().mean():.1f}, pads z {100*f.pads()[:,2].mean():.1f}, beak pitch {P._head_pitch_deg(env).mean():.0f}, body pitch {math.degrees(p.mean()):.0f}, "
                  f"nearest seg {100*dd.mean():.1f} cm at z {100*z.mean():.1f}, held {int(f.held().sum())}/{a.num_envs}, falls {int(fell.sum())}", flush=True)
    mon.report(); print("reward sums", {k: round(v, 2) for k, v in tot.items() if abs(v) > .005})
    if a.save: np.savez_compressed(a.save, qpos=np.stack(mon.q)); mujoco.mj_saveModel(env.sim.mj_model, a.save.replace(".npz", ".mjb"), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--baseline-kept", default="", help="kept %% per stage from the --zero run, e.g. 92,74,31")
    ap.add_argument("--baseline-shove", default="", help="shove cm per stage from the --zero run")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--zero", action="store_true", help="baseline: the clean scripted move, zero policy correction")
    ap.add_argument("--video", default="", help="mp4: env 0, a few moves at the hardest stage")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--motion", action="store_true", help="only look at how the body moves, phase by phase; without --checkpoint: the scripted move alone")
    ap.add_argument("--save", default="", help="with --motion: save the joint positions to this .npz")
    ap.add_argument("--stages", default="", help="comma list, default all")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.motion:
        return motion_only(a)

    import mjlab.tasks  # noqa: F401
    import microdog.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from microdog.sim2real_check import Monitor, harden
    import microdog.tasks.pick as P

    cfg = harden(P.microdog_pick_env_cfg(play=True), P.microdog_pick_env_cfg())
    cfg.scene.num_envs = a.num_envs
    if a.no_push:
        cfg.events.pop("push_robot", None)
    cfg.viewer.height, cfg.viewer.width = 480, 640
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 0.7, -15.0, 60.0
    env = ManagerBasedRlEnv(cfg, device=a.device, render_mode="rgb_array" if a.video else None)
    if not a.zero:
        sd = torch.load(a.checkpoint, map_location=a.device, weights_only=False)["actor_state_dict"]
        mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
        layers = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]

    def policy(obs):
        if a.zero:
            return torch.zeros(obs.shape[0], env.action_manager.total_action_dim, device=obs.device)
        x = (obs - mean) / (std + 1e-2)
        for j, (w, b) in enumerate(layers):
            x = x @ w.T + b
            if j < 3:
                x = torch.nn.functional.elu(x)
        return x

    pick = env.command_manager.get_term("pick")
    pick.scaffold_k = 1.0 if a.zero else 0.0  # 1 = play the scripted move
    mon = Monitor(env)
    motion = []
    steps = int(P.PERIOD / env.step_dt)
    k_bite = int(P.CLOSE_PHASE[1] * steps) + 2
    k_lift = int(P.LIFT_DONE_PHASE * steps)
    print(f"{'stage':>5s} {'noise cm':>8s} {'yaw deg':>7s} {'bite':>5s} {'lifted':>6s} {'kept':>5s} {'lift cm':>7s} {'shove cm':>8s} {'falls':>5s}")
    frames = []
    term_a = env.action_manager.get_term("joint_pos"); tnames = list(term_a._target_names); robot = env.scene["robot"]
    lim = robot.data.joint_pos_limits[0, term_a._target_ids]
    head_j = [tnames.index(n) for n in ("neck_pitch", "head_pitch")]
    is_head = torch.tensor([("neck" in n or "head" in n) for n in tnames], device=env.device)
    gates = []  # (name, value, limit, pass)
    def gate(name, v, limit, ok):
        gates.append((name, v, limit, bool(ok)))
    base_kept = [float(x) for x in a.baseline_kept.split(",")] if a.baseline_kept else []
    base_shove = [float(x) for x in a.baseline_shove.split(",")] if a.baseline_shove else []
    KEPT_FLOOR = (4.8, 7.8, 8.2)  # baseline - ~2 SE at 128 envs
    kept_by = {}
    for st, (_, noise, yaw) in enumerate(P.PLACE_STAGES):
        if a.stages and str(st) not in a.stages.split(","):
            continue
        pick.noise, pick.yaw_noise = noise, yaw
        obs, _ = env.reset()
        motion.append(MotionMonitor(env))  # feet flat / planted, body straight, balance
        falls, dead = 0, torch.zeros(a.num_envs, dtype=torch.bool, device=env.device)
        n = a.num_envs; pdev = torch.zeros(n, device=env.device); lipmin = torch.full((n,), 9.0, device=env.device)
        res = []; overrun = 0.0; margin = 9.0; herr = []
        late_p = torch.zeros(n, device=env.device); zmin = torch.full((n,), 9.0, device=env.device)
        for k in range(steps):
            with torch.no_grad():
                act = policy(obs["actor"])
                obs, _, term, _, _ = env.step(act)
                mon.step(act, term)
                motion[-1].step()
                ph = pick.phase(); p_, _, _ = P.body_attitude(env)
                pdev = torch.maximum(pdev, torch.rad2deg(p_.abs()))  # nose-dive
                lipmin = torch.minimum(lipmin, pick.lip_heights().amin(1))
                zmin = torch.minimum(zmin, robot.data.root_link_pos_w[:, 2])                                # v19 #6 torso height
                late_p = torch.where(ph >= P.LIFT_DONE_PHASE, torch.maximum(late_p, torch.rad2deg(p_.abs())), late_p)                                # #4c beak into floor
                res.append((term_a._raw_actions * term_a._scale).abs().cpu())                            # #4d residual size
                tgt = term_a._processed_actions
                overrun += float(P.target_overrun(env).sum()); margin = min(margin, float(torch.minimum(tgt - lim[:, 0], lim[:, 1] - tgt).min()))
                if float(ph.mean()) >= 0.72:                                                              # #4e final head pose
                    herr.append((robot.data.joint_pos[:, term_a._target_ids][:, head_j] - P.ref_joint_pos(env, [tnames[j] for j in head_j])).abs().mean().item())
            if term.any():
                print(f"  fall at {k * env.step_dt:.2f} s (phase {k / steps:.2f})", flush=True)
            dead |= term
            falls += int(term.sum())
            if a.video and st == len(P.PLACE_STAGES) - 1 and k % 2 == 0:
                frames.append(env.render())
            if k == int(P.CLOSE_PHASE[0] * steps) - 1:  # before the beak starts closing
                shove = 100 * torch.norm(pick.grab_point()[:, :2] - pick.spawn[:, :2], dim=1)  # (mean of all 7 segs was 2.6 cm off)
            if k == k_bite:
                d, _ = pick.in_beak()
                bite = d < P.HOLD_DIST
            if k == k_lift:
                lifted = pick.held()
                _, z = pick.in_beak()
                lift = 100 * (z - P.SOCK_R)
        kept = pick.held()
        _, zend = pick.in_beak(); send = 100 * (zend - P.SOCK_R)
        ok = ~dead
        f = lambda m: 100 * (m & ok).float().mean().item()
        lc = lift[lifted & ok].mean().item() if (lifted & ok).any() else 0.0
        print(f"{st:5d} {100*noise:8.1f} {torch.rad2deg(torch.tensor(yaw)).item():7.0f} {f(bite):4.0f}% {f(lifted):5.0f}% "
              f"{f(kept):4.0f}% {lc:7.1f} {shove[ok].mean().item():8.1f} {falls:5d}", flush=True)
        R = torch.cat(res); r95 = torch.quantile(R.float()[::max(1, len(R) // 20000)], 0.95, dim=0)
        legr, headr = float(r95[~is_head.cpu()].max()), float(r95[is_head.cpu()].max())
        pd95 = float(torch.quantile(pdev[ok], 0.95)) if ok.any() else 99.0; lm = 1000 * float(lipmin[ok].min()) if ok.any() else -99.0
        he = sum(herr) / max(1, len(herr))
        print(f"      pitch dev 95% {pd95:.1f} deg | lip min {lm:.1f} mm | residual 95% legs {legr:.3f} head {headr:.3f} rad "
              f"(worst {tnames[int(r95.argmax())]}) | target overrun {overrun:.3f}, min margin {margin:.3f} rad | hold head err {he:.3f} rad", flush=True)
        kmin = base_kept[st] - KEPT_FLOOR[st] if st < len(base_kept) else 0.0
        kept_by[st] = f(kept)
        gate(f"s{st} kept % (not worse)", f(kept), f">= {kmin:.0f}", f(kept) >= kmin)
        gate(f"s{st} falls", falls, "0", falls == 0)
        smax = max(0.5, base_shove[st] + 0.2) if st < len(base_shove) else 0.5
        gate(f"s{st} shove cm", shove[ok].mean().item(), f"<= {smax:.2f}", shove[ok].mean().item() <= smax)
        gate(f"s{st} body pitch deg 95%", pd95, "<= 40", pd95 <= 40.0)
        lp = float(torch.quantile(late_p[ok], 0.95)) if ok.any() else 99.0; zm = 100 * float(zmin[ok].min()) if ok.any() else 0.0
        se = float(send[kept & ok].mean()) if (kept & ok).any() else 0.0
        gate(f"s{st} pitch after lift deg 95%", lp, "<= 10", lp <= 10.0)
        gate(f"s{st} torso min height cm", zm, ">= 5", zm >= 5.0)
        gate(f"s{st} sock height at end cm", se, ">= 12", se >= 12.0)
        gate(f"s{st} lip min mm", lm, ">= -1", lm >= -1.0)
        gate(f"s{st} target overrun", overrun, "== 0", overrun <= 1e-6)
        gate(f"s{st} target margin rad", margin, ">= 0.03", margin >= 0.03)
        if not a.zero:
            hl = 0.15
            gate(f"s{st} hold head err rad", he, f"<= {hl}", he <= hl)
    mon.report(cfg, "sim-to-real check, all placement stages")
    for st, mm in enumerate(motion):
        print(f"placement stage {st}")
        gate(f"s{st} MOTION", 0, "PASS", mm.report())
    if not a.zero and len(base_kept) >= 3 and 1 in kept_by and 2 in kept_by:
        gate("beats scripted (s1+5 or s2+8)", max(kept_by[1] - base_kept[1], kept_by[2] - base_kept[2]), "s1>=+5 | s2>=+8",
             kept_by[1] >= base_kept[1] + 5 or kept_by[2] >= base_kept[2] + 8)
    print("== pick gates == (the self_collision and coat lines above also count near misses)")
    for nm, v, lim_, p in gates:
        print(f"  {'PASS' if p else 'FAIL'}  {nm:26s} {v if isinstance(v, int) else round(float(v), 3)!s:>8s} ({lim_})")
    print("  => PICK GATE", "PASS" if all(g[3] for g in gates) else "FAIL", flush=True)
    if a.video:
        import imageio

        imageio.mimsave(a.video, frames, fps=25)
        print("video:", a.video)


if __name__ == "__main__":
    main()
