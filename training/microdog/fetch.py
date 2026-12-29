"""Fetch switcher (state machine, no training). GO walk to a point behind the sock -> ALIGN creep until the sock is where the blind pick
expects it -> STOP settle + re-check -> PICK -> (sock in beak? else back up and retry) -> READY -> CARRY -> HALT -> PLACE -> BACK -> DONE.
Uses the true sock position (the camera comes later; --see adds noise). Skills: --pick and --walk checkpoints; place = pick bow, beak shut then open."""
import argparse, math, os, re, numpy as np, torch
import mjlab.tasks, microdog.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
import microdog.tasks.pick as P
from microdog.robot.build import build_spec, keyframe_poses
from microdog.sim2real_check import harden
from microdog.tasks.walk import microdog_walk_env_cfg
ap = argparse.ArgumentParser(); ap.add_argument("--pick", required=True); ap.add_argument("--walk", required=True)
ap.add_argument("--n", type=int, default=96); ap.add_argument("--seconds", type=float, default=50.); ap.add_argument("--video", default=""); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--diag",default="",help="npz: feet, start pose and beak landing of each pick"); ap.add_argument("--square",type=float,default=0.6,help="s held at STAND before the pick bow starts"); ap.add_argument("--side",type=float,default=0.,help="m: stand this far to the left, the beak lands 1.1 cm to the right"); ap.add_argument("--ab",action="store_true",help="--side on odd robots only"); ap.add_argument("--see", type=float, default=0., help="sock position noise m (constant per attempt)"); A = ap.parse_args(); D = "cuda:0"; N = A.n
GO, ALIGN, STOP, PICK, READY, CARRY, HALT, PLACE, BACK, DONE, FAIL, RETRY = range(12)
NAMES = ["walk to sock", "line up", "stop", "pick", "ready", "carry", "stop", "place", "step back", "done", "failed", "retry"]
cfg = harden(P.microdog_pick_env_cfg(play=True), P.microdog_pick_env_cfg()); cfg.scene.num_envs = N; cfg.episode_length_s = 1e6; cfg.seed = A.seed
cfg.terminations.pop("bad_pose", None); cfg.sim.mujoco.impratio = 100.0
env = ManagerBasedRlEnv(cfg, device=D); r = env.scene["robot"]; f = P._p(env); dt = env.step_dt; torch.manual_seed(A.seed)
def load(p):
    sd = torch.load(p, map_location=D, weights_only=False)["actor_state_dict"]; m, s = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
    L = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
    def pol(o):
        x = (o - m) / (s + 1e-2)
        for j, (w, b) in enumerate(L):
            x = x @ w.T + b
            if j < 3: x = torch.nn.functional.elu(x)
        return x
    return pol, m.shape[-1]
pick, _ = load(A.pick); walk, nw = load(A.walk); t = env.action_manager.get_term("joint_pos"); tn = list(t._target_names)
ps = t._scale.clone(); wd = microdog_walk_env_cfg(play=True).actions["joint_pos"].scale
ws = torch.tensor([next(v for k, v in wd.items() if re.fullmatch(k, n)) for n in tn], device=D).expand_as(ps).clone()
t.process_actions(torch.zeros(N, len(tn), device=D)); lo, hi_ = t._lo.clone().expand(N, -1), t._hi.clone().expand(N, -1); off = r.data.default_joint_pos[:, t._target_ids]
hn = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]; hi = [tn.index(n) for n in hn]
mm = build_spec(True, open_mouth=True).compile(); q = keyframe_poses(mm, True)["STAND"]; goal_head = torch.tensor([float(q[mm.jnt_qposadr[mm.joint(n).id]]) for n in hn], device=D)
state = torch.zeros(N, dtype=torch.long, device=D); clk = torch.zeros(N, device=D); tries = torch.zeros(N, dtype=torch.long, device=D)
f.phase = lambda: torch.where((state == PICK) | (state == PLACE), torch.clamp(clk / P.PERIOD, 0, 1.25), torch.where((state == READY) | (state == CARRY) | (state == HALT), 1.0, 0.0))
real_mouth = P.phase_mouth
def mouth(phi, open_rad, close_at):
    o = torch.clamp((phi - .30) / .06, 0, 1); c = torch.clamp((phi - .85) / .1, 0, 1); pl = P.MOUTH_CLOSED + o * (1 - c) * (open_rad - P.MOUTH_CLOSED)
    return torch.where(state == PLACE, pl, real_mouth(phi, open_rad, close_at))
P.phase_mouth = mouth
wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a)); U = lambda a, b, n=N: torch.empty(n, device=D).uniform_(a, b)
rot = lambda v, a: torch.stack([torch.cos(a) * v[:, 0] - torch.sin(a) * v[:, 1], torch.sin(a) * v[:, 0] + torch.cos(a) * v[:, 1]], 1)
def sock_pose():
    # aim at the straightest stretch of 3 segments (a dropped or kicked sock is bent): its middle, and its direction
    p = f.points()[:, :, :2]; ch = (p[:, 2:] - p[:, :-2]).norm(dim=2) - .004 * (torch.arange(p.shape[1] - 2, device=D) + 1 - (P.LEG_SEGS - 1) / 2).abs()
    i = ch.argmax(1); n_ = torch.arange(N, device=D); d = p[n_, i + 2] - p[n_, i]; mid = p[n_, i + 1]; st = bend() > .97
    g = f.grab_point()[:, :2]; d2 = p[:, P.LEG_SEGS - 1] - p[:, 0]; d = torch.where(st[:, None], d2, d)
    return torch.where(st[:, None], g, mid), torch.atan2(d[:, 1], d[:, 0])
kn = [list(r.joint_names).index(f"{l}_knee") for l in ("FL", "FR", "RL", "RR")]; bent0 = torch.zeros(N, 4, device=D)
def bend():  # how far the sock's leg tube is from straight: 1 = straight
    p = f.points()[:, :P.LEG_SEGS, :2]; return (p[:, -1] - p[:, 0]).norm(dim=1) / ((P.LEG_SEGS - 1) * P.SEG)
obs, _ = env.reset(); f._update_command()
root0 = r.data.root_link_pos_w[:, :2].clone(); ang, dist, sy = U(-math.pi, math.pi), U(.5, 1.2), U(-math.pi, math.pi)
sc = root0 + torch.stack([dist * torch.cos(ang), dist * torch.sin(ang)], 1); hl = (P.LEG_SEGS - 1) * P.SEG / 2
z = torch.zeros(N, device=D); sp = torch.cat([sc - hl * torch.stack([torch.cos(sy), torch.sin(sy)], 1), torch.full((N, 1), P.SOCK_R + .0005, device=D)], 1)
f.sock.write_root_link_pose_to_sim(torch.cat([sp, P.quat_from_euler_xyz(z, z, sy)], -1)); f.spawn[:, :2] = sc
ga, gd = U(-math.pi, math.pi), U(.5, 1.2); goal = sc + torch.stack([gd * torch.cos(ga), gd * torch.sin(ga)], 1)
nx = f.nominal_x if torch.is_tensor(f.nominal_x) else torch.full((N,), float(f.nominal_x), device=D)
see = torch.zeros(N, 2, device=D).uniform_(-A.see, A.see); err_f = torch.full((N, 3), 9., device=D); face = torch.zeros(N, device=D); okc = torch.zeros(N, device=D)
fell = torch.zeros(N, dtype=torch.bool, device=D); start = {}; log = {k: [] for k in ("err_pick", "picked", "t_pick")}; dropped = torch.zeros(N, dtype=torch.bool, device=D)
held_n = torch.zeros(N, device=D); flip = torch.zeros(N, device=D); ysh = A.side * (torch.arange(N, device=D) % 2 if A.ab else torch.ones(N, device=D)); sett = torch.zeros(N, device=D); rec = []; pk0 = torch.zeros(N, 3, device=D); feetb = torch.zeros(N, 8, device=D); jq0 = torch.zeros(N, len(tn), device=D); sk0, pads0, skc = (torch.zeros(N, 2, device=D) for _ in range(3)); padz = torch.zeros(N, device=D); land0 = torch.zeros(N, 3, device=D); naln = torch.zeros(N, device=D); err_at = torch.zeros(N, 3, device=D); first = torch.zeros(N, dtype=torch.bool, device=D); did = torch.zeros(N, dtype=torch.bool, device=D); tdone = torch.zeros(N, device=D); traj, tag = [], []
def go(m, s):
    state[m] = s; clk[m] = 0.; okc[m] = 0
STOPT = .8; LAND = .147  # measured: the placed sock ends 14.7 cm ahead of the body
for k in range(int(A.seconds / dt)):
    pos, yaw = r.data.root_link_pos_w[:, :2], r.data.heading_w; sg, sa = sock_pose(); sg = sg + see
    cmd = torch.zeros(N, 3, device=D)
    # --- GO: head for a point 25 cm behind the pick spot, on the side the robot comes from
    b = torch.atan2(*(sg - pos).flip(1).unbind(1)); c1, c2 = wrap(sa + math.pi / 2), wrap(sa - math.pi / 2)
    m = state == GO; newf = c2  # the pick is trained with the cuff on one side only (96% vs 78% first try the other way round); face = torch.where(m & (clk < dt), newf, face)
    near = (state == ALIGN) | (state == STOP); face = torch.where(near | m, c2, face)
    hv = torch.stack([torch.cos(face), torch.sin(face)], 1); spot = sg - (nx - .003)[:, None] * hv + ysh[:, None] * torch.stack([-hv[:, 1], hv[:, 0]], 1)  # 3 mm closer: misses came with the sock too far (+0.5 to +1.1 cm)
    def drive(tgt, final_yaw, slow_r=.25):
        e = tgt - pos; d = e.norm(dim=1); bear = torch.atan2(e[:, 1], e[:, 0]); far = d > slow_r
        he = wrap(torch.where(far, bear, final_yaw) - yaw); eb = rot(e, -yaw)
        vx = torch.where(far, .4 * torch.clamp(torch.cos(he), min=0) ** 2, torch.clamp(1.5 * eb[:, 0], -.25, .3)); vy = torch.where(far, 0., torch.clamp(1.5 * eb[:, 1], -.2, .2))
        return torch.stack([vx, vy, torch.clamp(2. * he, -1., 1.)], 1), d, wrap(final_yaw - yaw)
    rel = rot(pos - sg, -face); sd = torch.where(rel[:, 1] >= 0, 1., -1.); pre = spot - .15 * hv  # walk around the sock, not over it
    side_ = (rel[:, 0] > -.2) & (rel[:, 1].abs() < .32); past = (rel[:, 0] > -.2) & ~side_
    loc = torch.where(side_[:, None], torch.stack([rel[:, 0].clamp(-.1, .3), sd * .42], 1), torch.stack([z - .35, sd * .42], 1)); wp = sg + rot(loc, face)
    c, d, he = drive(torch.where((side_ | past)[:, None], wp, pre), face); d = torch.where(side_ | past, 9., d); cmd[m] = c[m]; go(m & (d < .05) & (he.abs() < .25), ALIGN)
    # --- ALIGN: all three errors at once, slowly
    e = rot(spot - pos, -yaw); er = torch.stack([e[:, 0], e[:, 1], wrap(face - yaw)], 1); err_f = torch.where(near[:, None], .9 * err_f.clamp(-1, 1) + .1 * er, er)
    m = state == ALIGN; ee = err_f; dl = ee[:, :2].norm(dim=1)  # the walk policy ignores < 0.08 m/s and < 0.3 rad/s (walk_small_cmd): firm steps only
    ln = torch.where((dl > .008)[:, None], ee[:, :2] / dl.clamp(min=1e-4)[:, None] * (2. * dl).clamp(.1, .15)[:, None], 0.)
    yw = torch.where(ee[:, 2].abs() > .08, torch.sign(ee[:, 2]) * (1.5 * ee[:, 2].abs()).clamp(.35, .6), 0.); v = torch.cat([ln, yw[:, None]], 1); cmd[m] = v[m]
    good = (err_f[:, 0].abs() < .008) & (err_f[:, 1].abs() < .008) & (err_f[:, 2].abs() < .12); okc = torch.where(m & good, okc + dt, torch.where(m, 0., okc)); go(m & (okc > .01), STOP)
    # --- STOP: settle, re-check, pick or line up again
    m = (state == STOP) & (clk > STOPT); naln += m; lx = (.001 * (naln - 4)).clamp(0, .004)  # a few robots kept re-lining-up forever: relax to 1.2 / 1.4 cm after several stops
    good = (err_f[:, 0].abs() < .008 + lx) & (err_f[:, 1].abs() < .010 + lx) & (err_f[:, 2].abs() < .2)
    p_ = m & good; err_at[p_] = err_f[p_]; go(p_, PICK); fx = torch.stack([(r.data.site_pos_w[:, f.foot_ids, :2].mean(1) - pos)[:, 0], (r.data.site_pos_w[:, f.foot_ids, :2].mean(1) - pos)[:, 1]], 1); bent0[p_] = torch.cat([rot(fx, -yaw), r.data.joint_pos[:, kn].abs().mean(1, keepdim=True), bend()[:, None]], 1)[p_]; go(m & ~good, ALIGN); tries[p_] += 1
    # --- PICK / result
    m = (state == PICK) & (clk < dt / 2) & (sett >= A.square - 1e-6)
    if m.any():
        flip[m] = torch.sign(wrap(sa - face))[m]; pk0[m] = torch.cat([pos, yaw[:, None]], 1)[m]; ft = r.data.site_pos_w[:, f.foot_ids, :2]; feetb[m] = torch.stack([rot(ft[:, j] - pos, -yaw) for j in range(4)], 1).flatten(1)[m]
        jq0[m] = r.data.joint_pos[:, t._target_ids][m]; sk0[m] = rot(f.grab_point()[:, :2] - pos, -yaw)[m]
    m = (state == PICK) & ((clk - .32 * P.PERIOD).abs() < dt / 2)
    if m.any(): pads0[m] = rot(f.pads()[:, :2] - pk0[:, :2], -pk0[:, 2])[m]; skc[m] = rot(f.grab_point()[:, :2] - pk0[:, :2], -pk0[:, 2])[m]; padz[m] = f.pads()[m, 2]
    held = f.held(); m = (state == PICK) & (clk >= P.PERIOD); first |= m & held & (tries == 1)
    for i in (m).nonzero().flatten().tolist(): rec.append(torch.cat([torch.stack([flip[i], ysh[i]]), feetb[i], jq0[i], sk0[i], pads0[i], skc[i], padz[i:i + 1], held[i:i + 1].float(), tries[i:i + 1].float()]).cpu().numpy()); log["err_pick"].append(err_at[i].tolist() + [float(held[i]), i, float(tries[i]), k * dt] + bent0[i].tolist())
    naln[m] = 0; go(m & held, READY); go(m & ~held & (tries < 3), RETRY); go(m & ~held & (tries >= 3), FAIL)
    m = state == RETRY; cmd[m, 0] = -.25; go(m & (clk > 1.5), GO)
    go((state == READY) & (clk > .6), CARRY)
    # --- CARRY: stop so that the beak (nx ahead) comes down on the goal
    m = state == CARRY; b = torch.atan2(*(goal - pos).flip(1).unbind(1)); hb = wrap(b - yaw); dg = (goal - pos).norm(dim=1)
    ex = dg - LAND; cc = torch.stack([torch.where(hb.abs() < .6, torch.sign(ex) * (1.5 * ex.abs()).clamp(.1, .35), .1), z, torch.where(hb.abs() > .08, torch.sign(hb) * (1.5 * hb.abs()).clamp(.35, .7), 0.)], 1); cmd[m] = cc[m] * torch.clamp(clk[m], max=1.)[:, None]
    lost = m & ~held; held_n = torch.where(lost, held_n + 1, 0.); L_ = held_n > 10; dropped |= L_; go(L_ & (tries < 3), RETRY); go(L_ & (tries >= 3), FAIL)
    go((state == CARRY) & ((dg - LAND).abs() < .02) & (hb.abs() < .15), HALT); go((state == HALT) & (clk > 1.), PLACE)
    m = (state == PLACE) & (clk < dt / 2); land0[m] = torch.cat([pos, yaw[:, None]], 1)[m]; m = (state == PLACE) & (clk >= 1.05 * P.PERIOD); go(m, BACK); m = state == BACK; cmd[m, 0] = -.3; mm_ = m & (clk > 1.5); tdone[mm_] = k * dt; go(mm_, DONE)
    bow = (state == PICK) | (state == READY) | (state == PLACE); w = ~bow
    tw = env.command_manager.get_term("twist"); tw.vel_command_b[:] = cmd; tw.is_standing_env[:] = cmd.abs().sum(1) < 1e-6
    t._scale = torch.where(w[:, None], ws, ps); t._lo = torch.where(w[:, None], -9., lo); t._hi = torch.where(w[:, None], 9., hi_)
    f._update_command(); o = obs["actor"].clone(); o[:, -3:] = f.obs
    with torch.no_grad(): a = torch.where(w[:, None], walk(o[:, :nw]), pick(o))
    sq = (state == PICK) & (sett < A.square); a = torch.where(sq[:, None], 0., a)  # STAND = zero action under the pick scales
    ah = (goal_head - off[:, hi]) / ws[:, hi]; a[:, hi] = torch.where(w[:, None], ah, a[:, hi])
    obs, _, term, _, _ = env.step(a); 
    if (term.bool() & ~fell).any(): print(f'  FALL at {k*dt:.1f}s in', [NAMES[state[i]] for i in (term.bool() & ~fell).nonzero().flatten().tolist()], flush=True)
    fell |= term.bool(); state[term.bool()] = FAIL; clk = torch.where((state == PICK) & (sett < A.square), clk, clk + dt); sett = torch.where(state == PICK, sett + dt, 0.)
    if A.video: traj.append(env.sim.data.qpos[:6].cpu().numpy().copy()); tag.append(state[:6].tolist())
    if k % 250 == 0: print(f"t {k*dt:4.0f}s " + " ".join(f"{NAMES[s]}:{int((state==s).sum())}" for s in range(12) if (state == s).any()), flush=True)
if A.diag: np.savez(A.diag, rec=np.array(rec), names=tn)
sg, _ = sock_pose(); de = (sg - goal).norm(dim=1); top = f.points()[:, :, 2].max(1).values; ok = (state == DONE) & (top < .05) & ~fell
E = np.array(log["err_pick"]) if log["err_pick"] else np.zeros((1, 4))
print(f"RESULT full fetch {int((ok & (de < .10)).sum())}/{N} (sock on floor within 10 cm of the goal), done {int((state==DONE).sum())}, first-try picks {int(first.sum())}/{N}, dropped while carrying {int(dropped.sum())}, falls {int(fell.sum())}")
print(f"  pick attempts {len(E)} success {100*E[:,3].mean():.0f}% | line-up error at pick (abs mean) x {100*abs(E[:,0]).mean():.1f} y {100*abs(E[:,1]).mean():.1f} cm yaw {np.degrees(abs(E[:,2]).mean()):.0f} deg")
for h in (1, 0):
    e = E[E[:, 3] == h] if E.shape[1] > 4 else E[:0]
    if len(e): print(f"  {'hit ' if h else 'MISS'} n {len(e)}: signed err x {100*e[:,0].mean():+.2f} y {100*e[:,1].mean():+.2f} cm | feet centre vs body x {100*e[:,7].mean():+.2f} y {100*e[:,8].mean():+.2f} cm | knees {e[:,9].mean():.2f} | sock straightness {e[:,10].mean():.2f} (min {e[:,10].min():.2f})")
if E.shape[1] > 4:
    for e in E[E[:, 3] == 0]: print(f"  miss robot {int(e[4])} try {int(e[5])} t {e[6]:.0f}s err {100*e[0]:+.1f} {100*e[1]:+.1f} cm {np.degrees(e[2]):+.0f} deg straightness {e[10]:.2f}")
print("  repeat attempts: tries->hit", {int(tt): f"{int(E[E[:,5]==tt][:,3].sum())}/{int((E[:,5]==tt).sum())}" for tt in np.unique(E[:, 5])} if E.shape[1] > 4 else "")
lb = rot(sg - land0[:, :2], -land0[:, 2])
if ok.any(): print(f"  sock lands at (body frame when the place starts) x {100*lb[ok][:,0].mean():.1f}+-{100*lb[ok][:,0].std():.1f} y {100*lb[ok][:,1].mean():.1f}+-{100*lb[ok][:,1].std():.1f} cm; nominal pick spot {100*float(nx[0]):.1f} cm")
if ok.any(): print(f"  sock to goal median {100*de[ok].median():.1f} cm, max {100*de[ok].max():.1f} | time median {tdone[ok].median():.0f} s, max {tdone[ok].max():.0f} s")
print(f"  stops per robot before the pick(s): mean {naln.mean():.1f} max {int(naln.max())}"); print("  end states", {NAMES[s] + str(s): int((state == s).sum()) for s in range(12) if (state == s).any()}, flush=True)
if A.video:
    import mujoco, imageio; from PIL import Image, ImageDraw
    m = env.sim.mj_model; m.vis.global_.offwidth = max(m.vis.global_.offwidth, 640); m.vis.global_.offheight = max(m.vis.global_.offheight, 480); d_ = mujoco.MjData(m)
    R = mujoco.Renderer(m, 480, 640); c = mujoco.MjvCamera(); c.distance, c.elevation = 1.5, -28; F = []
    qa = m.jnt_qposadr[[j for j in range(m.njnt) if m.jnt_type[j] == 0][0]]; G = goal.cpu().numpy(); vids = [e for e in range(6) if bool(ok[e])][:3] or [0, 1]
    for e in vids:
        la = None
        for k in range(0, len(traj), 3):
            if tag[k][e] == DONE and k > 0 and tag[max(0, k - 40)][e] == DONE: break
            d_.qpos[:] = traj[k][e]; mujoco.mj_forward(m, d_); tgt = d_.qpos[qa:qa+3] * [1, 1, 0] + [0, 0, .08]; la = tgt if la is None else .95 * la + .05 * tgt
            c.lookat[:] = la; c.azimuth = 60; R.update_scene(d_, c); s = R.scene
            mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([.07, .001, 0]), np.array([G[e][0], G[e][1], .001]), np.eye(3).flatten(), np.array([.2, .9, .3, .8], dtype=np.float32)); s.ngeom += 1
            im = Image.fromarray(R.render()); ImageDraw.Draw(im).text((12, 10), NAMES[tag[k][e]], fill=(255, 255, 255), font_size=26); F.append(np.asarray(im))
    imageio.mimsave(A.video, F, fps=25); print("video", A.video, len(F), "robots", vids, flush=True)
os._exit(0)
