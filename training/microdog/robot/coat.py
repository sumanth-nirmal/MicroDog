"""MicroDog v9 "coat": one organic shell over both ducks, modelled as a signed distance field.

Two egg-shaped volumes (a bigger chest over the front duck, smaller hips over the rear duck) blend
into a soft waist with a smooth minimum, so every transition is a curve. Hidden "envelopes" round
each duck's shell guarantee >= 0.8 mm clearance inside; all cut edges (hem arches over the legs, the
neck opening, the carry slot, the power-button holes) are rounded by smooth subtraction. The field is
meshed with marching cubes; spine.py splits it into the two printable halves and adds the screw bosses.

    python -m microdog.robot.coat      # preview: writes print/coat_body_frame.stl
"""
from __future__ import annotations

import numpy as np
import trimesh

from microdog.robot import spine as sp

VOX = 0.55  # mm
WALL = 2.0
# eggs: centre (x, y, z), radii (a, b, c), superellipsoid exponent
CHEST = ((50.0, 0.0, 9.0), (49.0, 40.0, 31.0), 2.6)  # centre raised: the belly tucks in above the legs
HIPS = ((-80.0, 0.0, 9.0), (47.0, 37.5, 31.0), 2.6)
WAIST = ((-17.0, 0.0, 4.0), (34.0, 34.0, 25.0), 2.2)  # the pinched waist between them
WAIST_K = 16.0  # smooth-union blend radius between chest and hips
# duck shells (torso frame) the coat must clear: rounded boxes, inflated by wall + clearance
SHELLS = (((9.4, -31.8, -16.4), (90.5, 31.8, 27.0)), ((-114.6, -31.8, -16.4), (-46.9, 31.8, 27.0)),
          ((-46.9, -17.8, 7.0), (-33.5, 17.8, 26.6)))
CLEAR = 0.9
NECK = ((23.0, -19.6, 6.0), (140.0, 19.6, 80.0))  # neck sweep: open above the front duck
EDGE_K = 1.2  # rounding of cut edges
FLUSH_Y = 34.0  # v11: the rear-most screw pads are a flat, flush face here (the walking thigh rolls past them)
FLUSH_R = 13.0
SCOOP = ((100.0, 0.0, 58.0), (62.0, 44.0, 31.0), 2.4)  # neckline: chest dips to shell height in front, head swings as on a stock duck


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _smax(a, b, k):
    return -_smin(-a, -b, k)


def _egg(P, egg):
    (cx, cy, cz), (a, b, c), n = egg
    q = (np.abs((P[..., 0] - cx) / a) ** n + np.abs((P[..., 1] - cy) / b) ** n + np.abs((P[..., 2] - cz) / c) ** n) ** (1 / n)
    return (q - 1) * min(a, b, c)


def _rbox(P, lo, hi, r):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2 - r
    q = np.abs(P - c) - h
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def outer_sdf(P):
    d = _smin(_smin(_egg(P, CHEST), _egg(P, WAIST), WAIST_K), _egg(P, HIPS), WAIST_K)
    for lo, hi in SHELLS:
        infl = WALL + CLEAR
        d = _smin(d, _rbox(P, np.array(lo) - infl, np.array(hi) + infl, 7.0), 4.0)
    return d


def coat_sdf(P):
    o = outer_sdf(P)
    d = np.maximum(o, -(o + WALL))  # hollow shell
    xs, zh = sp.hem_curve()
    hem = np.interp(P[..., 0], xs, zh)
    d = _smax(d, hem - P[..., 2], EDGE_K)  # open bottom with arches over the legs
    d = _smax(d, -_rbox(P, *NECK, 6.0), EDGE_K)  # neck opening
    d = _smax(d, -_egg(P, SCOOP), 3.0)  # scooped neckline
    for x, z in sp.screw_points():
        if x < -100:  # flat flush pad round the rear-most screw on each side
            cut = np.maximum(FLUSH_Y - np.abs(P[..., 1]), np.hypot(P[..., 0] - x, P[..., 2] - z) - FLUSH_R)
            d = _smax(d, -cut, 0.5)
    hx, hl, hw, _ = sp.HANDLE
    ov = np.sqrt(((P[..., 0] - hx) / hl) ** 2 + (P[..., 1] / hw) ** 2) - 1
    slot = np.maximum(ov * min(hl, hw), 12.0 - P[..., 2])
    d = _smax(d, -slot, 2.0)  # carry slot, generously rounded for fingers
    for x, y in sp.SWITCHES:
        hole = np.maximum(np.hypot(P[..., 0] - x, P[..., 1] - y) - sp.SWITCH_D / 2, 20.0 - P[..., 2])
        d = _smax(d, -hole, EDGE_K)
    return d


def mesh(sdf=coat_sdf) -> trimesh.Trimesh:
    from skimage.measure import marching_cubes

    lo = np.array([-140.0, -46.0, -12.0])
    hi = np.array([116.0, 46.0, 46.0])
    n = np.ceil((hi - lo) / VOX).astype(int) + 1
    axes = [lo[i] + VOX * np.arange(n[i]) for i in range(3)]
    vol = np.empty(n, np.float32)
    for i, x in enumerate(axes[0]):  # slab by slab keeps memory small
        Y, Z = np.meshgrid(axes[1], axes[2], indexing="ij")
        P = np.stack([np.full_like(Y, x), Y, Z], -1)
        vol[i] = sdf(P)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(VOX, VOX, VOX))
    m = trimesh.Trimesh(v + lo, f[:, ::-1], process=True)
    m.update_faces(m.nondegenerate_faces(height=1e-6))
    m.remove_unreferenced_vertices()
    parts = [b for b in m.split(only_watertight=False) if b.is_watertight and abs(b.volume) > 50]
    m = trimesh.util.concatenate(parts)
    trimesh.repair.fix_normals(m)
    if m.volume < 0:
        m.invert()
    return m


def wall_y(x, z, side=1, y0=30.0):
    """|y| of the coat's inner surface at (x, z), probing outward from y0."""
    ys = np.arange(y0, 50, 0.1)
    P = np.stack([np.full_like(ys, x), side * ys, np.full_like(ys, z)], -1)
    o = outer_sdf(P) + WALL
    k = np.argmax(o > 0)
    return ys[k]


if __name__ == "__main__":
    m = mesh()
    print("watertight", m.is_watertight, "volume cm3", round(m.volume / 1000, 1), "bounds", m.bounds.round(1).tolist())
    m.export(sp.OUT / "coat_body_frame.stl")
