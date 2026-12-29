"""Play every cute move once per robot with real physics (noise, pushes, random battery/friction) and score it against the script.
 python -m microdog.eval_cute [--checkpoint X] --moves a,b [--video out.mp4]   (no checkpoint = the bare script, no learning)"""
import argparse, math, os, torch, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", default=""); ap.add_argument("--moves", default="waddle,realduck,bow"); ap.add_argument("--n", type=int, default=64); ap.add_argument("--video", default=""); ap.add_argument("--calm", action="store_true"); ap.add_argument("--device", default="cuda:0"); A = ap.parse_args()
import mjlab.tasks, microdog.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from microdog.sim2real_check import Monitor, harden
from microdog.tasks import cute as C
cfg = harden(C.microdog_cute_env_cfg(play=True, moves=A.moves), C.microdog_cute_env_cfg(moves=A.moves)); cfg.scene.num_envs = A.n; cfg.episode_length_s = 1e6; cfg.seed = 3
if A.calm: cfg.events.pop("push_robot", None)
env = ManagerBasedRlEnv(cfg, device=A.device); c = env.command_manager.get_term("cute"); r = env.scene["robot"]; D = env.device; pol = None
if A.checkpoint:
    sd = torch.load(A.checkpoint, map_location=D, weights_only=False)["actor_state_dict"]; me, st = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]; L = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
    def pol(o):
        x = (o - me) / (st + 1e-2)
        for j, (w, b) in enumerate(L): x = x @ w.T + b; x = torch.nn.functional.elu(x) if j < 3 else x
        return x
na = env.action_manager.total_action_dim; stall = Monitor(env).limit; paths = {}
for k, name in enumerate(c.clip_names):
    c.force = k; mon = Monitor(env); obs, _ = env.reset(); N = int(c.ln[k]); alive = torch.ones(A.n, dtype=torch.bool, device=D); acc = torch.zeros(5, device=D); cnt = 0; load = torch.zeros(len(r.joint_names), device=D); foot = torch.zeros(1, device=D); q = []; when = []; p0 = r.data.root_link_pos_w.clone(); rise = []; hold = []; fa = [i for i, x in enumerate(r.joint_names) if x.split("/")[-1] in ("FL_ankle", "FR_ankle")]; P = c.P[c.st[k]:c.st[k] + N]
    with torch.no_grad():
        for t in range(N - 1):
            a = pol(obs["actor"]) if pol else torch.zeros(A.n, na, device=D); obs, _, term, _, _ = env.step(a); mon.step(a, term); f = alive & term.bool(); when += [round(t * .02, 1)] * int(f.sum()); alive &= ~term.bool()
            if not alive.any(): break
            i = c.idx(); e = (r.data.joint_pos - c.J[i]).abs(); w = c.world(); m = alive; acc += torch.stack([e[m][:, c.leg].mean(), e[m][:, c.head].mean(), C.tilt_dev(env)[m].mean(), (w[0] - r.data.root_link_pos_w)[m][:, :2].norm(dim=1).mean(), (w[2] - r.data.site_pos_w[:, c.foot_ids])[m].norm(dim=2).mean()]); cnt += 1
            if float(P[min(t + 1, N - 1), 2]) > C.STAND_H[True] + .04: rise.append(float((r.data.root_link_pos_w[m][:, 2] - C.STAND_H[True]).mean() / (P[min(t + 1, N - 1), 2] - C.STAND_H[True])))
            if name == "bow" and .6 <= t * .02 <= 1.9: g = r.data.projected_gravity_b; pit = lambda v: torch.rad2deg(torch.atan2(v[:, 0], -v[:, 2])); hold.append(torch.stack([pit(g), pit(c.G[i]), e[:, fa].mean(1), torch.rad2deg(c.yaw(r.data.root_link_quat_w) - c.yaw(c.oq)).add(180).remainder(360).sub(180), torch.rad2deg(c.yaw(c.R[i]))]))
            load = torch.maximum(load, (r.data.actuator_force[m].abs() / stall).quantile(.9, dim=0)); q.append(env.sim.data.qpos[:4].cpu().numpy().copy())
    x = (acc / max(cnt, 1)).tolist(); j = int(load.argmax()); print(f"CUTE {name:13s} finished {int(alive.sum())}/{A.n} (lost at s: {sorted(when)[:3]}..) | leg err {x[0]:.3f} head err {x[1]:.3f} rad, tilt err {math.degrees(x[2]):.1f} deg, body off by {100*x[3]:.1f} cm, feet off {1000*x[4]:.0f} mm | peak servo load {100*float(load[j]):.0f}% of its limit ({r.joint_names[j]})", flush=True)
    go = P[-1, :2] - P[0, :2]
    if float(go.norm()) > .05 and alive.any(): h = C.quat_apply(c.oq, torch.cat([go, go[:1] * 0]).expand(A.n, 3))[:, :2]; print(f"      TRAVEL {float((((r.data.root_link_pos_w - p0)[:, :2] * h).sum(1) / h.norm(dim=1) ** 2)[alive].mean()):.2f} of the scripted {100 * float(go.norm()):.0f} cm (gate 0.8)")
    if rise: print(f"      RISE {np.mean(rise):.2f} of the scripted rise over {len(rise) * .02:.1f} s, robots still up (gate 0.8)")
    if hold:
        h = torch.stack(hold)[:, :, alive]; w = h[:-10]; x, y = w[:, 3] - w[:, 3].mean(0), w[:, 4] - w[:, 4].mean(0); wig = (x * y).sum(0) / (y * y).sum(0)  # swing in step with the script: drift and jitter do not count
        print(f"      HOLD nose down {float(h[:, 0].mean()):.1f} of {float(h[:, 1].mean()):.1f} deg scripted (gate 85-115%) | front ankles off {float(h[:, 2].mean()):.3f} rad (gate 0.10) | wiggle {float(wig.mean()):.2f} of the scripted swing (gate 0.70)")
    if when: print(f"      median time lost {np.median(when):.1f} s")
    s = mon.results(); print("     ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if not isinstance(v, (dict, list))}, flush=True); paths[name] = (q, alive[:4].tolist()); A.video and np.savez(A.video.replace('.mp4', '') + f'_{name}_q.npz', q=np.array(q), ref=c.st[k].item())
if A.video:
    import mujoco, imageio.v2 as io; from PIL import Image, ImageDraw
    v = env.sim.mj_model; v.vis.global_.offwidth, v.vis.global_.offheight = 640, 480; d = mujoco.MjData(v); R = mujoco.Renderer(v, 480, 640); W = []
    for name, (q, ok) in paths.items():
        e = ok.index(True) if True in ok else 0; cam = mujoco.MjvCamera(); cam.distance, cam.elevation = .7, -12; la = None
        x = q[0][e][3:7]; hd = math.degrees(math.atan2(2 * (x[0] * x[3] + x[1] * x[2]), 1 - 2 * (x[2] ** 2 + x[3] ** 2))); cam.azimuth = hd + (158 if name == "waddle" else 125)
        for t in range(0, len(q), 2):
            d.qpos[:] = q[t][e]; mujoco.mj_forward(v, d); g = np.array([*d.qpos[:2], .09]); la = g if la is None else .9 * la + .1 * g; cam.lookat[:] = la; R.update_scene(d, cam); im = Image.fromarray(R.render()); ImageDraw.Draw(im).text((12, 10), name.replace("_", " "), fill=(255, 255, 255), font_size=24); W.append(np.asarray(im))
    io.mimsave(A.video, W, fps=25, macro_block_size=8); print("video", A.video, flush=True)
os._exit(0)
