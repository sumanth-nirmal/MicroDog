"""Cute MicroDog moves, scripted: body path + body offsets + stepping feet + head, solved by IK at 50 Hz.
  python -m microdog.cute_clips [names]   -> logs_live/cute/<name>.mp4 + checks (joint speed, reach, collisions, balance) + logs_live/cute/<name>.npz
Units: mm, degrees, seconds. pitch + = nose down, roll + = right side down, yaw + = left. neck + leans back, head + = beak down."""
import math, sys, numpy as np, mujoco
from pathlib import Path
from scipy.optimize import least_squares
from microdog.robot.poses import _model, _rot
from microdog.robot.build import STAND_H, LEG_ORDER
FPS, OUT = 50, Path("logs_live/cute"); m, stand, foot, names = _model(); d = mujoco.MjData(m)
FL, FR, RL, RR = LEG_ORDER; adr = lambda n: m.jnt_qposadr[m.joint(n).id]
LJ = {l: [f"{l}_{j}" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")] for l in LEG_ORDER}; HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
sin, pi = math.sin, math.pi


def ch(*kv):
    """(t, value) pairs -> smooth curve."""
    T, V = zip(*kv)
    def f(t):
        if t <= T[0]: return V[0]
        if t >= T[-1]: return V[-1]
        j = int(np.searchsorted(T, t, side="right")) - 1; u = (t - T[j]) / (T[j + 1] - T[j]); return V[j] + (V[j + 1] - V[j]) * (.5 - .5 * math.cos(pi * u))
    return f
def win(t, a, b, r=.25): return ch((a, 0), (a + r, 1), (b - r, 1), (b, 0))(t)
def osc(t, a, b, hz, amp, r=.25, ph=0.): return amp * win(t, a, b, r) * sin(2 * pi * (hz * (t - a) + ph))
Z = lambda t: 0.
class Move:
    def __init__(s, T, note, x=Z, y=Z, z=Z, roll=Z, pitch=Z, yaw=Z, neck=None, head=None, hyaw=Z, hroll=Z, mouth=Z, path=None, gait=None, free=None, lock=None, cam=(0.62, 125, -14), rate=1., paws=None, bal=None, feet=None):
        s.feet = feet  # leg -> t -> (position m, heading deg, in the air?): a whole foot path given directly
        s.paws, s.bal, s.shift = paws or {}, bal, None  # paws: leg -> t -> (forward, left, up mm, toes-down deg); bal: keep the balance point this many mm inside the feet on the floor
        s.rate = rate; s.T, s.note, s.c = T, note, dict(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw); s.hc = (neck or (lambda t: 20.), head or (lambda t: 20.), hyaw, hroll); s.mouth, s.path, s.gait, s.free, s.lock, s.cam = mouth, path or (lambda t: (0., 0., 0.)), gait, free, lock, cam


def toes_up(leg, deg):
    """Front of the foot tipped up by deg with the heel resting on the floor where it was. Negative: heel up, toes resting."""
    g = m.geom(f"{leg}_foot_collision").id; k = m.geom_dataid[g]; d.qpos[:] = stand; mujoco.mj_kinematics(m, d); v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - foot[leg]
    w = v @ _rot(0, math.radians(-deg), 0).T; j = w[:, 2].argmin(); fl = v[v[:, 2] < v[:, 2].min() + .002][:, 0]; back = fl.min() if deg > 0 else fl.max(); return ((back - w[j, 0]) * 1e3 * min(1., abs(deg) / 10), 0., (v[:, 2].min() - w[j, 2]) * 1e3, -deg, True)


def footprint(mv, leg, t):
    px, py, pyaw = mv.path(t); return _rot(0, 0, math.radians(pyaw)) @ foot[leg] + np.array([px, py, 0]) / 1e3, pyaw
def foot_at(mv, leg, t):
    """Planted foot, or a step: (position, heading, in the air?)"""
    if mv.feet: return mv.feet[leg](t)
    if not mv.gait: return (*footprint(mv, leg, 0), False)
    t0, t1, hz, duty, lift = mv.gait; ph = {FL: 0., RR: 0., FR: .5, RL: .5}[leg]; sw = (1 - duty) / hz; cur = footprint(mv, leg, t0)
    for k in range(200):
        ts = t0 + (k + ph) / hz
        if ts > t1 or ts > t: break
        land = footprint(mv, leg, min(ts + sw + duty / hz / 2, mv.T) if ts + 1 / hz <= t1 else mv.T)
        if t < ts + sw:
            u = (t - ts) / sw; e = .5 - .5 * math.cos(pi * u); p = cur[0] + (land[0] - cur[0]) * e; p = p + [0, 0, lift / 1e3 * sin(pi * u) ** 2]; return p, cur[1] + (land[1] - cur[1]) * e, True
        cur = land
    return cur[0], cur[1], False


SOLE = {}
def hull(sup):
    """floor polygon under the feet that are down, as half planes a.x + b <= 0"""
    from scipy.spatial import ConvexHull; P = []
    for l in sup:
        g = m.geom(f"{l}_foot_collision").id; k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]; P.append(w[w[:, 2] < w[:, 2].min() + .003][:, :2])
    return ConvexHull(np.concatenate(P)).equations if P else None
def margin(i): return -1e3 * (i[5][:, :2] @ i[2][:2] + i[5][:, 2]).max() if i[5] is not None else -99.
def balanced(mv, rounds=3):
    """Lean the body so the balance point stays inside the feet on the floor, starting before a paw lifts."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    for _ in range(rounds):
        Q, info = solve(mv); S = np.zeros((len(Q), 2))
        for k, i in enumerate(info):
            c = i[2][:2].copy()
            for _ in range(60): e = i[5][:, :2] @ c + i[5][:, 2] + mv.bal / 1e3; j = e.argmax(); c -= max(e[j], 0) * i[5][j, :2]
            S[k] = c - i[2][:2]; h = Q[k][3:7]; yw = 2 * math.atan2(h[3], h[0]); S[k] = [math.cos(yw) * S[k][0] + math.sin(yw) * S[k][1], -math.sin(yw) * S[k][0] + math.cos(yw) * S[k][1]]
        S = np.where(np.abs(maximum_filter1d(S, 21, 0)) > np.abs(minimum_filter1d(S, 21, 0)), maximum_filter1d(S, 21, 0), minimum_filter1d(S, 21, 0)); S = gaussian_filter1d(S, 5, axis=0)
        mv.shift = S if mv.shift is None else mv.shift + S
    return solve(mv)


def solve(mv):
    Q, info = [], []; q = stand.copy(); headref = None; hb = m.body("head_bottom_head_shell").id
    for i in range(int(mv.T / mv.rate * FPS) + 1):
        t = min(i / FPS * mv.rate, mv.T); c = {k: f(t) for k, f in mv.c.items()}; px, py, pyaw = mv.path(t); H = _rot(0, 0, math.radians(pyaw))
        R = H @ _rot(math.radians(-c["roll"]), math.radians(c["pitch"]), math.radians(c["yaw"])); q[:3] = H @ (np.array([c["x"], c["y"], 0]) / 1e3) + np.array([px, py, 0]) / 1e3 + [0, 0, STAND_H[True] + c["z"] / 1e3]
        quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.flatten()); q[3:7] = quat
        for n, f in zip(HEAD, mv.hc): r = m.jnt_range[m.joint(n).id]; q[adr(n)] = np.clip(math.radians(f(t)), r[0] + .03, r[1] - .03)
        if mv.shift is not None: q[:3] += H @ np.array([*mv.shift[i], 0.])
        q[adr("mouth")] = np.clip(math.radians(mv.mouth(t)), 0, .5); err, air = 0., []
        for l in LEG_ORDER:
            a = [adr(j) for j in LJ[l]]; rg = np.array([m.jnt_range[m.joint(j).id] for j in LJ[l]]); mid, half = rg.mean(1), np.diff(rg)[:, 0] / 2; lo, hi = mid - .9 * half + .061, mid + .9 * half - .061; lo[3], hi[3] = (max(lo[3], -.62), hi[3]) if l[1] == 'L' else (lo[3], min(hi[3], .62)); fb = m.site_bodyid[m.site(f"{l}_foot").id]  # the leg is straight at -57 deg of knee: stay short of that, or it can flip through; same limits as the policy may command (CuteAction)
            tgt, fy, up = foot_at(mv, l, t); w, pose = mv.free[l](t) if mv.free and l in mv.free else (0., None); pw = mv.paws[l](t) if l in mv.paws else (0, 0, 0, 0); up = up or (pw[2] > .5 and len(pw) == 4); tgt = tgt + _rot(0, 0, math.radians(fy)) @ np.array(pw[:3]) / 1e3; qz = np.array([math.cos(math.radians(fy) / 2), 0, 0, math.sin(math.radians(fy) / 2)]); fq = np.zeros(4); mujoco.mju_mulQuat(fq, qz, foot[l + "_q"]); mujoco.mju_mulQuat(fq, np.array([math.cos(math.radians(pw[3]) / 2), 0, math.sin(math.radians(pw[3]) / 2), 0]), fq.copy()) if pw[3] else None
            def res(x):
                q[a] = x; d.qpos[:] = q; mujoco.mj_kinematics(m, d); dq = np.zeros(3); mujoco.mju_subQuat(dq, d.xquat[fb], fq); dq = d.xmat[fb].reshape(3, 3) @ dq
                return np.r_[10 * (d.site(f"{l}_foot").xpos - tgt), .3 * dq[0], ((.4 if mv.feet else .12) if up else 1) * dq[1], .1 * dq[2], .03 * x[0], .01 * (x - prev)]
            prev = np.clip(q[a] if i else stand[a], lo, hi); x = prev
            if w < 1:
                x = least_squares(res, prev, bounds=(lo, hi)).x
                if np.abs(res(x)[:3]).max() > .015: x = min([x] + [least_squares(res, np.clip(stand[a] + k * np.array([0, 0, 1, 1, 1]), lo, hi), bounds=(lo, hi)).x for k in (0., .25, -.25)], key=lambda v: np.square(res(v)).sum())  # stuck: start again
                err = max(err, 1e2 * np.abs(res(x)[:3]).max()) if w == 0 else err
            if w > 0: x = (1 - w) * x + w * np.clip([math.radians(v) * (1 if k == 0 or l[1] == "L" else -1) for k, v in enumerate(pose)], lo, hi)
            q[a] = x
            if up or w > 0: air.append(l)
        if mv.lock and mv.lock(t) > 0:  # head nailed to the air
            a = [adr(n) for n in HEAD]; rg = np.array([m.jnt_range[m.joint(n).id] for n in HEAD]); base = q[a].copy()
            if headref is None: d.qpos[:] = q; mujoco.mj_kinematics(m, d); headref = d.xpos[hb].copy(), d.xquat[hb].copy()
            def hres(x):
                q[a] = x; d.qpos[:] = q; mujoco.mj_kinematics(m, d); dq = np.zeros(3); mujoco.mju_subQuat(dq, d.xquat[hb], headref[1]); return np.r_[12 * (d.xpos[hb] - headref[0]), .8 * dq, .002 * (x - base)]
            x = least_squares(hres, base, bounds=(rg[:, 0], rg[:, 1])).x; w = mv.lock(t); q[a] = (1 - w) * base + w * x
        d.qpos[:] = q; mujoco.mj_forward(m, d); bad = {}
        for k in d.contact[:d.ncon]:
            b = [m.body(m.geom_bodyid[g]).name for g in k.geom]
            if k.dist < -.002: bad[tuple(b)] = round(-1e3 * k.dist, 1)
        sup = [l for l in LEG_ORDER if l not in air]; err > 3 and "-v" in sys.argv and print(f"  t {t:.2f} err {err:.1f} air {air}", {l: np.degrees(q[[adr(j) for j in LJ[l]]]).round(0).tolist() for l in LEG_ORDER}); info.append((err, bad, d.subtree_com[0].copy(), sup, d.xpos[hb].copy(), hull(sup))); Q.append(q.copy())
    return np.array(Q), info


def room(Q):
    """Worst gap between a leg's own parts (mm) and worst distance of a leg joint to what the policy may command (rad)."""
    G = lambda b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and (m.geom_contype[g] or m.geom_conaffinity[g])]; f = np.zeros(6); D = []; jr = (9., "", 0.)
    P = [(a, b) for h, s in (("FL_hip_l", "left"), ("FR_hip_l_2", "right"), ("RL_hip_l", "left"), ("RR_hip_l_2", "right")) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, h) >= 0 for part in ("leg", "ankle") for a in G(h) for b in G(f"{h[:2]}_{part}_{s}")]
    for i in range(0, len(Q), 2):
        d.qpos[:] = Q[i]; mujoco.mj_forward(m, d); v = [mujoco.mj_geomDistance(m, d, a, b, .05, f) for a, b in P]; D.append(1e3 * min(x for x in v if x != 0))
        for l in LEG_ORDER:
            for j in LJ[l]: lo, hi = m.jnt_range[m.joint(j).id]; jr = min(jr, ((hi - lo) / 2 * .9 - .06 - abs(Q[i][adr(j)] - (lo + hi) / 2), j, i / FPS))
    D = np.array([np.median(D[max(0, k - 1):k + 2]) for k in range(len(D))]); return (D.min(), 2 * D.argmin() / FPS), jr  # the distance routine sometimes returns exactly 0 for parts 20 mm apart: skipped
def check(name, Q, info):
    g, jr = room(Q); print(f"ROOM {name:14s} legs' own parts at least {g[0]:.1f} mm apart (at {g[1]:.1f}s) | joints at least {jr[0]:.2f} rad inside the command limit ({jr[1]} at {jr[2]:.1f}s)")
    V = np.abs(np.gradient(Q[:, 7:], 1 / FPS, axis=0)); j = np.unravel_index(V.argmax(), V.shape); bad = {}
    for _, b, *_ in info:
        for k, v in b.items(): bad[k] = max(bad.get(k, 0), v)
    M_ = [margin(i) for i in info]; w = int(np.argmin(M_)); print(f"BAL  {name:14s} balance point at worst {M_[w]:.0f} mm inside the feet (at {w/FPS:.1f}s, feet down {info[w][3]})")
    print(f"CUTE {name:14s} {len(Q)/FPS:.1f}s | foot error {max(i[0] for i in info):.1f} mm | peak joint speed {V.max():.1f} rad/s ({names[j[1]]} at {j[0]/FPS:.1f}s; cap 14.2) | overlaps mm {dict(sorted(bad.items(), key=lambda x: -x[1])[:4])}", flush=True)


def video(name, Q, mv, size=(480, 640)):
    import imageio.v2 as imageio; from PIL import Image, ImageDraw
    v = mujoco.MjModel.from_xml_path("microdog/robot/scene.xml"); v.vis.global_.offwidth, v.vis.global_.offheight = size[1], size[0]; dv = mujoco.MjData(v); r = mujoco.Renderer(v, *size); c = mujoco.MjvCamera(); c.distance, c.azimuth, c.elevation = mv.cam; W = []; la = None
    for k in range(0, len(Q), 2):
        dv.qpos[:] = Q[k]; mujoco.mj_forward(v, dv); g = np.array([Q[k][0], Q[k][1], .09]); la = g if la is None else .9 * la + .1 * g; c.lookat[:] = la; r.update_scene(dv, c); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((12, 10), mv.note, fill=(255, 255, 255), font_size=24); W.append(np.asarray(im))
    imageio.mimsave(OUT / f"{name}.mp4", W + [W[-1]] * 8, fps=25, macro_block_size=8); return W


# ------------------------------------------------------------------ the moves
def moves():
    M = {}
    # waddle: rolls onto the loaded side, head counter-rolls a little late and pokes forward on every step
    hz = 1.5; sp = 60.; go = ch((.4, 0), (.9, 1), (4.6, 1), (5.0, 0)); X = np.cumsum([sp * go(i / 200) / 200 for i in range(1300)]); W = lambda t, lag=0., a=1.: a * go(t) * sin(2 * pi * hz * (t - .4 - lag) + pi / 2 * 0)
    M["waddle"] = Move(6.2, "Waddle Parade", path=lambda t: (X[min(int(t * 200), 1299)], 0, 0), gait=(.4, 5.7, hz, .52, 12), y=lambda t: W(t, 0, -4), roll=lambda t: W(t, 0, 8.5), yaw=lambda t: W(t, .08, 3), pitch=lambda t: -3 * go(t), z=lambda t: 10 * go(t),
        neck=lambda t: 20 + go(t) * (-8 - 11 * math.cos(2 * pi * 2 * hz * (t - .45))), head=lambda t: 20 + go(t) * (2 - 9 * math.cos(2 * pi * 2 * hz * (t - .45))), hroll=lambda t: W(t, .08, -14), hyaw=ch((2.0, 0), (2.3, 48), (3.1, 48), (3.4, 0)), mouth=ch((2.35, 0), (2.45, 26), (2.6, 2), (2.72, 26), (2.9, 0)), cam=(.7, 158, -10))
    # real duck: stands on its back legs
    # weight goes over the back feet FIRST (all four down), then the front paws leave the floor; the landing is the same in reverse
    wv = lambda t: ch((DK[5], 0), (2.6, 1), (6.0, 1), (8.6 - DK[5], 0))(t); dang = lambda t: (wv(t), (0, 6, 35 + osc(t, 2.8, 6.0, 1.3, 7), 75, 40))
    bp = ch((.2, 0), (.7, 6), (1.6, -12), (2.8, -65), (5.8, -65), (7.0, -12), (7.8, 0)); wob = lambda t: osc(t, 5.0, 5.7, 2.6, 4, .15)
    he = ch((.9, 0), (DK[0], DK[4]), (6.4, DK[4]), (7.2, DK[4]), (7.8, 0)); tip = lambda l: (lambda t: toes_up(l, -he(t)) if he(t) > .5 else (0, 0, 0, 0))  # front heels come up first: longer reach, so the body can rise before the paws leave
    M["realduck"] = Move(8.4, "I'm A Real Duck", bal=11, pitch=lambda t: bp(t) + wob(t), x=ch((.2, 0), (.7, 0), (DK[0], DK[1]), (2.2, -56), (2.8, -58), (5.8, -58), (6.4, -56), (7.0, DK[1]), (7.7, 0)), z=ch((.2, 0), (.7, -4), (DK[0], DK[2]), (2.2, 48), (2.8, 54), (5.8, 54), (6.4, 48), (7.0, DK[2]), (7.3, .8 * DK[2]), (8.2, 0)), free={FL: dang, FR: dang}, paws={l: tip(l) for l in (FL, FR)},
        neck=ch((.2, 20), (.7, -10), (1.6, DK[3]), (2.8, -30), (5.8, -30), (7.2, 20)), head=ch((.2, 20), (.7, 25), (1.6, 15), (2.8, 35), (5.8, 35), (7.2, 20)), hyaw=ch((3.0, 0), (3.3, 40), (3.8, 40), (4.2, -40), (4.7, -40), (5.0, 0), (7.4, 0), (7.7, 35), (8.1, 0)), mouth=ch((3.35, 0), (3.45, 25), (3.6, 0), (4.25, 0), (4.35, 25), (4.5, 0), (5.0, 0), (5.15, 16), (5.7, 16), (6.0, 0)), cam=(.72, 120, -8))
    # the play bow: chest on the floor, front toes up, bottom up, wiggle, 2.5 s
    b_ = ch((0, 0), (.6, 1), (1.9, 1), (2.5, 0)); wg = lambda t: 6.5 * sin(2 * pi * (t - .6) / .36) * win(t, .55, 1.75, .1)
    M["bow"] = Move(2.8, "Play Bow", pitch=lambda t: BP[0] * b_(t), z=lambda t: BP[1] * b_(t), x=lambda t: BP[2] * b_(t), yaw=wg, y=lambda t: -60 * sin(math.radians(wg(t))), paws={l: (lambda t, l=l: (lambda o: (o[0] + BP[5] * b_(t), *o[1:]))(toes_up(l, BP[3] * b_(t))) if b_(t) > .01 else (0, 0, 0, 0)) for l in (FL, FR)},
        neck=lambda t: 20 + (math.degrees(.6) - 20) * b_(t), head=lambda t: 20 + (BP[4] - 20) * b_(t), cam=(.5, 135, -15))
    return M
DK = [1.6, -46., 29., 38., 25., 1.5]  # real duck at paw lift-off: time, shift back, height, neck, front heels up, lift-off time
BP = [18.6, 13.2, 6.7, 46., 8., 5.]  # nose down, chest drop, shift, toes up, head, front feet forward


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for n, mv in moves().items():
        if [a for a in sys.argv[1:] if a[0] != '-'] and n not in sys.argv[1:]: continue
        Q, info = balanced(mv) if mv.bal else solve(mv); check(n, Q, info); np.savez(OUT / f"{n}.npz", q=Q); W = video(n, Q, mv)
        from PIL import Image
        s = [Image.fromarray(W[i]).resize((320, 240)) for i in np.linspace(0, len(W) - 1, 12).astype(int)]; im = Image.new("RGB", (1280, 720)); [im.paste(f, (320 * (i % 4), 240 * (i // 4))) for i, f in enumerate(s)]; im.save(OUT / f"{n}.png")
