"""python -m microdog.eval_kick --checkpoint X [--speed .45] [--video out.mp4]: 12 s ball-kicking runs with noise and pushes."""
import argparse, math, os, torch, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--speed", type=float, default=.45); ap.add_argument("--n", type=int, default=64); ap.add_argument("--video", default=""); ap.add_argument("--device", default="cuda:0"); A = ap.parse_args()
import mjlab.tasks, microdog.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from microdog.sim2real_check import Monitor, harden
from microdog.tasks import kick as C
cfg = harden(C.microdog_kick_env_cfg(play=True), C.microdog_kick_env_cfg()); cfg.scene.num_envs = A.n; cfg.episode_length_s = 1e6; cfg.seed = 3; cfg.commands["twist"].ranges.lin_vel_x = (A.speed, A.speed)
env = ManagerBasedRlEnv(cfg, device=A.device); D = env.device; c = env.command_manager.get_term("ball"); r = env.scene["robot"]
sd = torch.load(A.checkpoint, map_location=D, weights_only=False)["actor_state_dict"]; me, st = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]; L = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
def pol(x):
    x = (x - me) / (st + 1e-2)
    for j, (w, b) in enumerate(L): x = x @ w.T + b; x = torch.nn.functional.elu(x) if j < 3 else x
    return x
HB = r.find_bodies("head_bottom_head_shell")[0][0]; hw = []; mon = Monitor(env); obs, _ = env.reset(); alive = torch.ones(A.n, dtype=torch.bool, device=D); T = torch.zeros(A.n, device=D); P = torch.zeros(A.n, device=D); fall = lost = 0; nl = P.clone(); np0 = P.clone(); kept = alive.clone(); first = P.clone(); both = []; ys = []; xs = []; hd_ = []; vy_ = []; wv = []; p0 = r.data.root_link_pos_w.clone(); p1 = p0.clone(); q = []
with torch.no_grad():
    for t in range(600):
        a = pol(obs["actor"]); obs, _, term, _, _ = env.step(a); mon.step(a, term); fall += int((alive & term.bool()).sum()); alive &= ~term.bool(); gone = alive & (c.n_lost > nl); lost += int(gone.sum()); kept &= ~gone; nl = c.n_lost.clone(); first[kept & alive] = (t + 1) * .02
        T += alive * .02; hw.append(r.data.body_link_ang_vel_w[alive][:, HB].norm(dim=1).pow(2).mean().item() if alive.any() else 0); P += (c.n_pass - np0) * alive; np0 = c.n_pass.clone(); p1[alive] = r.data.root_link_pos_w[alive]; both.append(c.both[alive].mean().item() if alive.any() else 0); xs.append(torch.where(alive, c.p[:, 0] + C.SPOT, torch.nan).cpu().numpy()); hd_.append(torch.rad2deg(c.herr()[alive].abs()).cpu().numpy()); wv.append(((c.lat - c.mid)[alive] ** 2).mean().item()); vy_.append(c.vy[alive].abs().mean().item()); ys.append(torch.where(alive, c.p[:, 1], torch.nan).cpu().numpy()); q.append(env.sim.data.qpos[:min(16, A.n)].cpu().numpy().copy())
        if not alive.any(): break
y = np.array(ys); print(f"KICK speed {A.speed}: ball kept all 12 s {int((kept&alive).sum())}/{A.n}, first loss after {first.mean():.1f} s on average, {10*lost/float(T.sum()):.2f} losses per 10 s, falls {fall} | passes/s {(P.sum()/T.sum()):.2f} | real speed {((p1-p0)[:, :2].norm(dim=1).sum()/T.sum()):.3f} m/s | ball swing {1000*np.nanmedian(np.nanpercentile(y,90,axis=0)-np.nanpercentile(y,10,axis=0)):.0f} mm | squeezed {100*np.mean(both):.1f}% of the time")
X = np.array(xs); d = ((p1 - p0)[:, :2]); h0 = c.h0; fw = d[:, 0] * h0.cos() + d[:, 1] * h0.sin(); sd_ = -d[:, 0] * h0.sin() + d[:, 1] * h0.cos(); print(f"   STRAIGHT heading off {np.mean(np.concatenate(hd_)):.1f} deg avg, {np.percentile(np.concatenate(hd_), 95):.1f} p95 | ended {100*sd_.abs().mean():.1f} cm to the side (average {100*sd_.mean():+.1f}, + = left) after {100*fw.mean():.0f} cm forward | body weave {100*np.sqrt(np.mean(wv)):.1f} cm RMS | BALL ahead of the toes (> 11.6 cm) {100*np.nanmean(X[~np.isnan(X)] > .116):.0f}% of the time, median {100*np.nanmedian(X):.0f} cm"); print(f"   head turning rate {np.sqrt(np.mean(hw)):.2f} rad/s RMS"); j = mon.jl_per / max(mon.steps if hasattr(mon, "steps") else len(q), 1); o = j.argsort(descending=True)[:6].tolist(); print("   joints at their limits (relative):", [(r.joint_names[i], round(float(j[i]), 3)) for i in o]); print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in mon.results().items() if not isinstance(v, (dict, list))}, flush=True)
if hasattr(env, "ball_decel"):
    dc = env.ball_decel; print("   FLOORS " + " | ".join(f"slowdown {lo:.2f}-{hi:.2f}: {(P[m].sum()/T[m].sum()):.2f} kicks/s, kept {int((kept&alive)[m].sum())}/{int(m.sum())}" for lo, hi in ((.10, .167), (.167, .233), (.233, .30)) for m in [(dc >= lo) & (dc < hi + 1e-6)]))
if A.video:
    import mujoco, imageio.v2 as io
    e = int(first[:16].argmax()); v = env.sim.mj_model; v.vis.global_.offwidth, v.vis.global_.offheight = 640, 480; d = mujoco.MjData(v); R = mujoco.Renderer(v, 480, 640); W = []; la = None
    for k in range(0, min(len(q), int(T[e] / .02) + 1), 2):
        d.qpos[:] = q[k][e]; mujoco.mj_forward(v, d); x = d.qpos[3:7]; hd = math.degrees(math.atan2(2 * (x[0] * x[3] + x[1] * x[2]), 1 - 2 * (x[2] ** 2 + x[3] ** 2))); g = np.array([d.qpos[0] + .08 * math.cos(math.radians(hd)), d.qpos[1] + .08 * math.sin(math.radians(hd)), .06]); la = g if la is None else .9 * la + .1 * g; row = []
        for az, el, ds in ((180, -20, .75), (110, -14, .75)): cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = ds, el, hd * (k == 0) + az; cam.lookat[:] = la; cam.azimuth = az + H0 if k else az + (H0 := hd); R.update_scene(d, cam); row.append(R.render().copy())
        W.append(np.hstack(row))
    io.mimsave(A.video, W, fps=25, macro_block_size=16); print("video", A.video, f"robot {e}, ball kept {float(first[e]):.1f} s", flush=True)
os._exit(0)
