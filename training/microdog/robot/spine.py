"""MicroDog "tandem" spine: the printed part (two mirror rails) that joins two stock Micro Ducks.

Layout: a whole Micro Duck in front (head, shells, battery, its
board and IMU, unchanged) and a second Micro Duck behind it with its head removed, both facing
forward, hip-yaw axes 124 mm apart. The spine is a saddle: two side cheeks that bolt onto the
ducks' own shell screws, joined across the gap between the ducks by a deck and two bulkheads.

    microduck_rl/.venv/bin/pip install manifold3d       # only needed to regenerate the STL
    microduck_rl/.venv/bin/python -m microdog.robot.spine

Every number below is measured on Pollen's meshes (microduck_rl robot/microduck/assets), in the
duck's trunk_base frame:

* Each shell is held to the power_support (battery holder) by M2/M2.5 screws through the shell
  side. The two TOP ones per side, at trunk (x, z) = (-35.9, 25.5) and (11.4, 26.3), sit in a
  5.0 mm counterbore whose screw-head seat is 1 mm of shell wall at |y| = 30.0. The shell side
  around them is flat, |y| <= 31.7, with no other openings.
* The spine's bosses (4.6 mm) drop into those counterbores and seat on the same 1 mm wall the
  stock screw head used. Under-head seat moves out by exactly GRIP_ADD = 4.0 mm, so each of the
  8 screws is replaced by the SAME screw 4 mm longer: the tip ends exactly where it did.
* Gap between the ducks (torso frame, measured on every trunk mesh): front duck x >= 9.44
  (shell back, battery); rear duck x <= -39.1 below z 9.5 and x <= -33.5 above it for |y| < 20
  (its empty neck-mount walls), x <= -46.9 for |y| >= 20. The spine keeps >= 1.5 mm off all of it.

Print: deck down (as exported), no supports. Every face is either on the bed or vertical; the
cable/lightening windows in the bulkheads are slots open to the bulkhead's free edge.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).parent / "print"

# ---- layout (mm, MicroDog torso frame: x forward, y left, z up)
HIP_DX = 124.0  # front-rear hip-yaw axis spacing (= the old tub design)
DUCK_HIP_X = 7.14386  # duck: yaw axis x in trunk frame
DUCK_HIP_Z = -5.0  # duck: yaw2roll origin z in trunk frame
HIP_Z = -20.0  # MicroDog torso origin sits 20 mm above the yaw2roll origins (keeps STAND_H etc.)
TRUNK_Z = HIP_Z - DUCK_HIP_Z  # = -15: duck trunk_base origin in the torso frame
FRONT_X = HIP_DX / 2 - DUCK_HIP_X  # front duck trunk origin
REAR_X = -HIP_DX / 2 - DUCK_HIP_X  # rear duck trunk origin

# ---- duck shell screws used (trunk frame x, z), |y| of the head seat, counterbore
SCREWS_TRUNK = ((-35.9, 25.5), (11.4, 26.3))
SEAT_Y = 30.0  # stock screw-head seat (1 mm shell wall), both sides

# ---- spine
GRIP_ADD = 4.0
# v11 coat: the 4 rear-most screws are flat-head (90-degree countersunk M2.5, 4 mm longer than stock),
# head flush with a flat pad face at |y| = coat.FLUSH_Y so the walking rear thigh rolls past them
CHEEK_IN = 32.0  # cheek inner face |y| (0.3 mm off the shell)
CHEEK_T = 4.0
CHEEK_OUT = CHEEK_IN + CHEEK_T
SEAT_OUT = SEAT_Y + GRIP_ADD  # = 34.0: new head seat |y|
BOSS_D = 4.4  # 0.3 mm radial clearance in the 5.0 mm shell counterbore (centres measured within 0.24 mm)
HOLE_D = 3.0  # shell holes are 2.8 (M2.5 class) into a 2.2 pilot: M2.5 screws. 3.0 because horizontal printed holes shrink
PAD_D = 7.0  # pad around each boss: rests on the shell side's high points round the counterbore (|y| 31.39..31.62)
PAD_Y = 31.62
HEAD_CBORE = 5.6  # clears M2 (3.8) and M2.5 (4.5) cap heads
TOP_Z = 19.0  # flat top of the whole part (= print bed)
BAND_Z0 = 5.0  # cheek band bottom where it runs along the shells
DECK_T = 3.0
FRONT_BULK_X = 7.9  # front bulkhead's front face (front duck from x = 9.44)
REAR_BULK_X = -32.0  # rear bulkhead's back face, full height (rear duck up to x = -33.5 for |y| < 20)
NECK_CLEAR_X = -32.0  # deck rear edge for |y| < NECK_CLEAR_Y (rear duck's neck walls up to x = -33.5)
NECK_CLEAR_Y = 20.0
DECK_REAR_X_OUT = -45.4  # deck rear edge for |y| >= NECK_CLEAR_Y (rear shell up to x = -46.9)
GAP_Z0 = BAND_Z0  # the gap box is as tall as the band (5..19): legs folded up behind never reach z > 5 below |hip_pitch| 0.4
BULK_T = 2.4
SLOT = (16.0, 8.0)  # cable window (width y, height z) in each bulkhead, open at the bottom
END_R = 7.0  # fully rounded lower ends (band is 14 mm tall)
# paw-print trail debossed in each rail's outer face, walking forward (+x): (x, z) of each paw centre
PAW_DEPTH = 0.8
STYLE = "coat"  # "coat": SDF organic coat (v9); "jacket": bean-shaped coat over both ducks (v3); "body": middle body (v2); "rail": plain rails (v1)
SPLIT_GAP = 0.6  # the spine is printed as two mirror rails that meet on the centre plane
PLA_KG_PER_MM3 = 1.24e-6 * 0.85


def screw_points() -> list[tuple[float, float]]:
    """(x, z) of the 4 screws per side in the torso frame."""
    pts = []
    for tx in (FRONT_X, REAR_X):
        for sx, sz in SCREWS_TRUNK:
            pts.append((tx + sx, TRUNK_Z + sz))
    return pts


def _prism(poly_xz, y0, y1):
    """Extrude a polygon given in the x-z plane between y0 and y1."""
    from shapely.geometry import Polygon

    m = trimesh.creation.extrude_polygon(Polygon(poly_xz), y1 - y0)  # along +z of (x, y)
    # map (x, y, z) -> (x, z_extrude -> y, y -> z)
    T = np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    return m


def _cyl_y(x, z, d, y0, y1, n=48):
    c = trimesh.creation.cylinder(radius=d / 2, height=y1 - y0, sections=n)
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    c.apply_translation([x, (y0 + y1) / 2, z])
    return c


def _csink_y(x, z, side, y_face, d_face=5.0, d_hole=3.0, out=1.5, n=48):
    """90-degree countersink along y for a flat-head screw whose head top sits at |y| = y_face."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    y_in = y_face - (d_face - d_hole) / 2
    ring = lambda y, r: np.c_[x + r * np.cos(a), np.full(n, side * y), z + r * np.sin(a)]
    return trimesh.convex.convex_hull(np.vstack([ring(y_in, d_hole / 2), ring(y_face + out, d_face / 2 + out)]))


def _teardrop_y(x, z, d, y0, y1, n=48):
    """Hole along y whose top (in the printed, flipped part: torso -z) is a 45-degree point: prints without support."""
    r = d / 2
    a = np.linspace(-np.pi / 4, 5 * np.pi / 4, n)  # circle from -45 to 225 deg (torso frame), tip at -90 deg
    pts = [(x + r * np.cos(t), z + r * np.sin(t)) for t in a] + [(x, z - r * np.sqrt(2))]
    return _prism(pts, y0, y1)


def _box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    return b


def cheek_outline() -> list[tuple[float, float]]:
    """Side profile (x, z): a band along both ducks at the screw height, full height across the gap."""
    xs = [p[0] for p in screw_points()]
    x0, x1 = min(xs) - 5.0, max(xs) + 5.0
    g0, g1 = DECK_REAR_X_OUT, FRONT_BULK_X
    r = END_R
    pts = [(x1, TOP_Z), (x0, TOP_Z), (x0, BAND_Z0 + r)]  # square corners on the bed edge
    pts += [(x0 + r - r * np.cos(a), BAND_Z0 + r - r * np.sin(a)) for a in np.linspace(0, np.pi / 2, 8)[1:]]
    if GAP_Z0 < BAND_Z0:  # deeper cheeks across the gap
        pts += [(g0, BAND_Z0), (g0, GAP_Z0), (g1, GAP_Z0), (g1, BAND_Z0)]
    pts += [(x1 - r, BAND_Z0)]
    pts += [(x1 - r + r * np.sin(a), BAND_Z0 + r - r * np.cos(a)) for a in np.linspace(0, np.pi / 2, 8)[1:]]
    return pts


def build() -> trimesh.Trimesh:
    """The spine in the torso frame (mm)."""
    import manifold3d  # noqa: F401  (trimesh boolean engine)

    solids, holes = [], []
    for side in (1, -1):
        y0, y1 = (CHEEK_IN, CHEEK_OUT) if side > 0 else (-CHEEK_OUT, -CHEEK_IN)
        solids.append(_prism(cheek_outline(), y0, y1))
        for x, z in screw_points():
            by0, by1 = (SEAT_Y, CHEEK_IN + 0.01) if side > 0 else (-CHEEK_IN - 0.01, -SEAT_Y)
            solids.append(_cyl_y(x, z, BOSS_D, by0, by1))
            py0, py1 = (PAD_Y, CHEEK_IN + 0.01) if side > 0 else (-CHEEK_IN - 0.01, -PAD_Y)
            solids.append(_cyl_y(x, z, PAD_D, py0, py1))
            holes.append(_cyl_y(x, z, HOLE_D, side * SEAT_Y - 1, side * (CHEEK_OUT + 1)))
            cb0, cb1 = sorted((side * SEAT_OUT, side * (CHEEK_OUT + 1)))
            holes.append(_teardrop_y(x, z, HEAD_CBORE, cb0, cb1))
    # deck: full width behind the front bulkhead, narrowed at the back to clear the rear duck's neck walls
    yi = CHEEK_IN + 0.5
    solids.append(_box(NECK_CLEAR_X, FRONT_BULK_X, -NECK_CLEAR_Y - 0.5, NECK_CLEAR_Y + 0.5, TOP_Z - DECK_T, TOP_Z))
    for side in (1, -1):
        ya, yb = sorted((side * NECK_CLEAR_Y, side * yi))
        solids.append(_box(DECK_REAR_X_OUT, FRONT_BULK_X, ya, yb, TOP_Z - DECK_T, TOP_Z))
    # bulkheads
    fb = (FRONT_BULK_X - BULK_T, FRONT_BULK_X)
    rb = (REAR_BULK_X, REAR_BULK_X + BULK_T)
    solids.append(_box(*fb, -yi, yi, GAP_Z0, TOP_Z))
    solids.append(_box(*rb, -yi, yi, GAP_Z0, TOP_Z))
    # cable windows, open at the bulkhead's bottom edge
    for x0, x1 in ((fb[0] - 1, fb[1] + 1), (rb[0] - 1, rb[1] + 1)):
        holes.append(_box(x0, x1, -SLOT[0] / 2, SLOT[0] / 2, GAP_Z0 - 1, GAP_Z0 + SLOT[1]))
    part = trimesh.boolean.union(solids, engine="manifold")
    part = trimesh.boolean.difference([part] + holes, engine="manifold")
    assert part.is_watertight and part.volume > 0
    return part


def build_rails() -> dict[str, trimesh.Trimesh]:
    """The spine split on the centre plane into left and right rails.

    A one-piece saddle cannot be fitted: its bosses reach into the shell counterbores (|y| 30)
    while the shells are 31.8 wide above them, so the part would have to spread ~1.8 mm per side.
    Each rail goes on from the side, its 4 bosses dropping straight into the counterbores, and is
    held by 2 screws in each duck, so each rail alone ties the two ducks together.
    """
    import manifold3d  # noqa: F401

    full = {"coat": build_coat, "jacket": build_jacket, "body": build_body}.get(STYLE, build)()
    big = 500.0
    rails = {}
    for name, (y0, y1) in (("left", (SPLIT_GAP / 2, big)), ("right", (-big, -SPLIT_GAP / 2))):
        r = trimesh.boolean.intersection([full, _box(-big, big, y0, y1, -big, big)], engine="manifold")
        assert r.is_watertight and r.volume > 0 and r.body_count == 1
        rails[name] = r
    return rails


# ---- v2 "middle body": a rounded hollow body piece that fills the gap between the ducks like a third
# shell, carried by the same cheeks and screws. Each half slides in from its side and prints on its
# outer face (no supports: every overhang is a rounded edge near the bed or a 1.3 mm counterbore lip).
BODY_X0 = -46.4  # rear end, beside the rear shell (which starts at x <= -46.9 for |y| >= 20)
BODY_X1 = 9.0  # front end (front duck from x = 9.44)
BODY_ZB = -8.0  # open bottom
BODY_ZT = 28.5  # roof top, 1.5 mm above the shell tops (27.0)
NECK_WALL_Y = 18.8  # rear duck's empty neck walls |y| <= 17.8, up to x = -33.5, z <= 25.8
NECK_FRONT_X = -33.0
ROOF_Z0 = 26.3  # roof over the rear duck's empty neck hole
WALL = 2.0
EDGE_R = 4.0  # outer edge round-over (cheek layer |y| 32..36)
FILLET_R = 9.0  # side-view fillets where the cheek band grows into the body


def _poly_prism(poly, y0, y1):
    from shapely.geometry import Polygon

    polys = [poly] if isinstance(poly, Polygon) else list(poly.geoms)
    parts = [_prism(list(pp.exterior.coords)[:-1], y0, y1) for pp in polys if pp.area > 0.5]
    return parts


def body_outlines():
    """Side outlines (x, z) as shapely polygons: the cheek layer and the core inside the gap."""
    from shapely.geometry import Polygon, box

    band = Polygon(cheek_outline())
    block = box(BODY_X0, BODY_ZB, BODY_X1, BODY_ZT)
    cheek = band.union(block).buffer(FILLET_R, join_style=1).buffer(-FILLET_R, join_style=1)
    cheek = cheek.buffer(-6.0, join_style=1).buffer(6.0, join_style=1)
    core = block.buffer(-6.0, join_style=1).buffer(6.0, join_style=1)
    core_mid = box(NECK_FRONT_X, BODY_ZB, BODY_X1, BODY_ZT).buffer(-6.0, join_style=1).buffer(6.0, join_style=1)
    roof = box(BODY_X0, ROOF_Z0, NECK_FRONT_X + 6.0, BODY_ZT).buffer(-1.0, join_style=1).buffer(1.0, join_style=1)
    core_mid = core_mid.union(roof.intersection(core))
    return cheek, core, core_mid


def build_body() -> trimesh.Trimesh:
    import manifold3d  # noqa: F401

    cheek, core, core_mid = body_outlines()
    solids, holes = [], []
    for side in (1, -1):
        sy = lambda a, b: tuple(sorted((side * a, side * b)))
        # cheek layer with rounded outer edges: thin slabs, each outline shrunk on a quarter circle
        n = 16
        for i in range(n):
            ya, yb = CHEEK_IN + EDGE_R * i / n, CHEEK_IN + EDGE_R * (i + 1) / n
            t = (ya + yb) / 2 - CHEEK_IN
            t0 = EDGE_R / np.sqrt(2)  # round from the side face to 45 deg, then a 45 deg chamfer to the bed
            shrink = EDGE_R - np.sqrt(EDGE_R**2 - min(t, t0) ** 2) + max(t - t0, 0.0)
            solids += _poly_prism(cheek.buffer(-shrink, join_style=1), *sy(ya, yb + 0.01))
        # core in the gap: full outline beside the neck walls, shortened in front of them
        solids += _poly_prism(core, *sy(NECK_WALL_Y, CHEEK_IN + 0.01))
        solids += _poly_prism(core_mid, *sy(SPLIT_GAP / 4, NECK_WALL_Y + 0.01))
        for x, z in screw_points():
            solids.append(_cyl_y(x, z, BOSS_D, *sy(SEAT_Y, CHEEK_IN + 0.01)))
            solids.append(_cyl_y(x, z, PAD_D, *sy(PAD_Y, CHEEK_IN + 0.01)))
            holes.append(_cyl_y(x, z, HOLE_D, *sy(SEAT_Y - 1, CHEEK_OUT + 1)))
            holes.append(_cyl_y(x, z, HEAD_CBORE, *sy(SEAT_OUT, CHEEK_OUT + 1)))
    # hollow: open at the bottom and on the centre plane, 2 mm walls
    zt = BODY_ZT - WALL
    holes.append(_box(NECK_FRONT_X + WALL, BODY_X1 - WALL, -(CHEEK_OUT - WALL), CHEEK_OUT - WALL, BODY_ZB - 1, zt))
    for side in (1, -1):
        holes.append(_box(BODY_X0 + WALL, NECK_FRONT_X + WALL + 1, *sorted((side * (NECK_WALL_Y + WALL), side * (CHEEK_OUT - WALL))), BODY_ZB - 1, zt))
    # cable windows through the end walls, open at the bottom edge
    for x0, x1 in ((BODY_X1 - WALL - 1, BODY_X1 + 1), (NECK_FRONT_X - 1, NECK_FRONT_X + WALL + 1)):
        holes.append(_box(x0, x1, -SLOT[0] / 2, SLOT[0] / 2, BODY_ZB - 1, BODY_ZB + SLOT[1]))
    part = trimesh.boolean.union(solids, engine="manifold")
    part = trimesh.boolean.difference([part] + holes, engine="manifold")
    assert part.is_watertight and part.volume > 0
    return part


def print_ready_side(m: trimesh.Trimesh, side: int) -> trimesh.Trimesh:
    """Outer face on the bed (left half: +y down; right half: -y down)."""
    p = m.copy()
    p.apply_transform(trimesh.transformations.rotation_matrix(-side * np.pi / 2, [1, 0, 0]))
    p.apply_translation(-p.bounds[0])
    return p


def print_ready(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Flat top (z = TOP_Z) on the bed: flip about x, drop to z = 0."""
    p = m.copy()
    p.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    p.apply_translation(-p.bounds[0])
    return p


def load_body_frame() -> trimesh.Trimesh:
    """The exported body-frame STL (no manifold3d needed)."""
    return trimesh.load(OUT / "spine_body_frame.stl")



# ---- v3 "jacket": a soft bean-shaped back shell over BOTH ducks, like a dog's coat. Superellipse
# sections lofted along x, haunches wider and higher than the waist, a collar where the neck comes
# out, a curled tail, and finger holes over both ducks' power buttons. Same 8 screws, two halves.
J_X0, J_X1 = -132.0, 106.0
J_END_R = (17.0, 15.0)  # rear / front end round-over length
J_END_P = 2.0  # rear / front end of the jacket
J_ZC = 2.0  # section centre height
J_ZB = -6.0  # open bottom edge
J_N = 3.2  # superellipse exponent (section) and end rounding exponent (plan/side)
J_WALL = 2.0
J_W = 40.0  # superellipse half width; cut flat at J_FLAT (0.87 W), where the curve rises at >= 45 deg
J_FLAT = 39.4  # sides cut flat here: each half prints lying on this face
NECK_SLOT_X = 23.0  # neck sweeps forward of x = 34.6 (z <= 34) for |y| <= 17.9
NECK_SLOT_Y = 19.6
SWITCHES = ((23.0, 22.5), (-101.0, 22.5))  # duck power push-buttons (x, y), tops at z = 26.9
SWITCH_D = 13.0
HEM_Z = -8.0  # bottom edge between the legs
HEM_ARCH = ((62.0, 8.0, 38.0), (-62.0, 4.0, 34.0))
FRONT_ARCH = (16.0, 100.0, 5.5, 9.0)  # (x from, x to, hem z, ramp length): clear of the screw pads (z >= 6)
REAR_ARCH = (-110.0, -20.0, 5.5, 9.0)  # (x from, x to, hem z, ramp): clear of the rear screw pads (z >= 6)
REAR_HAUNCH = (-96.0, -72.0, 23.0, 6.0, 20.0)  # rounded window over the rear thigh roll-out (duck shell shows through)
REAR_TUCK = (-97.0, -120.0, 3.0)  # (start x, end x, hem z at the end) of the rump sweep  # (x, top z, half width): soft arches over the hips
HANDLE = (-17.0, 10.0, 24.0, 3.0)  # finger slot across the back: 20 x 48 mm  # carry hole on the back at the balance point (x, half length, half width, rim)


def _smooth_bump(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


PEBBLE = True  # v8: rounded "pebble" volumes over each duck, pinched waist (prints with light tree supports)
P_DUCKS = ((9.0, 92.0), (-115.0, -45.0))  # x spans of the two duck shells
P_W = (32.5, 40.0)  # half width at the waist / over a duck
P_TOP = (31.0, 37.5)  # top z at the waist / over a duck


def _plateau(x):
    s = 0.0
    for a, b in P_DUCKS:
        s = max(s, 1 / (1 + np.exp(-(x - a) / 4.0)) * 1 / (1 + np.exp((x - b) / 4.0)))
    return s


def jacket_profile(x):
    """(half width, top height above J_ZC) of the outer surface at x, before end rounding."""
    if PEBBLE:
        k = _plateau(x)
        w, top = P_W[0] + (P_W[1] - P_W[0]) * k, P_TOP[0] + (P_TOP[1] - P_TOP[0]) * k
        d = max(J_X0 + J_END_R[0] - x, x - (J_X1 - J_END_R[1]), 0.0)
        Lr = J_END_R[0] if x < 0 else J_END_R[1]
        e = max(1 - min(d / Lr, 1.0) ** J_END_P, 0.0) ** (1 / J_END_P)
        return w * e, (top - J_ZC) * e
    haunch = _smooth_bump(x, 52.0, 22.0) + _smooth_bump(x, -72.0, 24.0)
    w = J_W + 0.0 * haunch  # constant width: the flat side panel is the print bed face
    top = 29.6 + 6.0 * haunch
    d = max(J_X0 + J_END_R[0] - x, x - (J_X1 - J_END_R[1]), 0.0)
    Lr = J_END_R[0] if x < 0 else J_END_R[1]
    e = max(1 - min(d / Lr, 1.0) ** J_END_P, 0.0) ** (1 / J_END_P)
    return w * e, (top - J_ZC) * e


def _loft(scale_w=0.0, scale_h=0.0, nx=180, na=96, x0=J_X0, x1=J_X1):
    """Closed lofted superellipse solid, offset inward by scale_* mm (approximate normal offset)."""
    xs = np.linspace(x0, x1, nx)
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    cy = np.sign(c) * np.abs(c) ** (2 / J_N)
    sz = np.sign(s) * np.abs(s) ** (2 / J_N)
    rings = []
    for x in xs:
        w, h = jacket_profile(x)
        w, h = max(w - scale_w, 0.05), max(h - scale_h, 0.05)
        rings.append(np.c_[np.full(na, x), w * cy, J_ZC + h * sz])
    V = np.vstack(rings)
    F = []
    for i in range(nx - 1):
        for j in range(na):
            a0, a1 = i * na + j, i * na + (j + 1) % na
            b0, b1 = a0 + na, a1 + na
            F += [[a0, b0, b1], [a0, b1, a1]]
    V = np.vstack([V, [[x0, 0, J_ZC]], [[x1, 0, J_ZC]]])
    c0, c1 = len(V) - 2, len(V) - 1
    for j in range(na):
        F.append([c0, (j + 1) % na, j])
        F.append([c1, (nx - 1) * na + j, (nx - 1) * na + (j + 1) % na])
    m = trimesh.Trimesh(V, np.array(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _tube(path, radii):
    """Union of convex hulls of consecutive spheres: a smooth tapered tube along path."""
    import manifold3d  # noqa: F401

    sph = []
    for p, r in zip(path, radii):
        b = trimesh.creation.icosphere(subdivisions=2, radius=r)
        b.apply_translation(p)
        sph.append(b)
    hulls = [trimesh.util.concatenate([sph[i], sph[i + 1]]).convex_hull for i in range(len(sph) - 1)]
    return trimesh.boolean.union(hulls, engine="manifold")


WIN_RIB = 4.0  # rib width between windows
WIN_ROUND = 6.0  # window corner radius
WIN_TOP = 21.0  # windows stay below this z (flat part of the side)
WIN_HEM = 4.5  # rib along the hem
WIN_PAD_R = 7.5  # solid disc kept round each screw
WIN_SEEDS = ((-100, 8), (-80, 6), (-58, 9), (-36, 7), (-18, 9), (0, 7), (22, 9), (42, 7), (80, 8))


def hem_curve():
    """Bottom edge z(x) of the jacket: flat between the legs, soft arches over the hips."""
    xs = np.linspace(J_X0 - 5, J_X1 + 5, 300)
    zh = np.full_like(xs, HEM_Z)
    for ax, az, aw in HEM_ARCH:
        u = np.clip(np.abs(xs - ax) / aw, 0, 1)
        zh = np.maximum(zh, HEM_Z + (az - HEM_Z) * (0.5 + 0.5 * np.cos(np.pi * u)) ** 0.6)
    if STYLE == "coat":  # front legs steer the skates with hip_yaw: a flat-topped arch over the whole front duck
        a0, a1, top, ramp = FRONT_ARCH
        u = np.clip(np.minimum(xs - (a0 - ramp), (a1 + ramp) - xs) / ramp, 0, 1)
        zh = np.maximum(zh, HEM_Z + (top - HEM_Z) * (3 * u**2 - 2 * u**3))
    if STYLE == "coat":  # v11: the same flat-topped arch over the rear legs (walking thighs brushed the v10 hem)
        a0, a1, top, ramp = REAR_ARCH
        u = np.clip(np.minimum(xs - (a0 - ramp), (a1 + ramp) - xs) / ramp, 0, 1)
        zh = np.maximum(zh, HEM_Z + (top - HEM_Z) * (3 * u**2 - 2 * u**3))
        a0, a1, top2, ramp2, rampf = REAR_HAUNCH  # taller scallop between the rear screw pads: the thigh rolls out here
        u = np.clip(np.minimum((xs - (a0 - ramp2)) / ramp2, ((a1 + rampf) - xs) / rampf), 0, 1)  # steep by the pad, long sweep forward
        zh = np.maximum(zh, HEM_Z + (top2 - HEM_Z) * (3 * u**2 - 2 * u**3))
    if STYLE == "coat":  # tucked-up rump: the hem sweeps up behind the rear legs (skate glide folds the shins there)
        x0, x1, lift = REAR_TUCK
        u = np.clip((x0 - xs) / (x0 - x1), 0, 1)
        zh = np.maximum(zh, HEM_Z + (lift - HEM_Z) * (3 * u**2 - 2 * u**3))
    return xs, zh


def side_windows(xs, zh):
    """Side openings: the topology-optimised voids (print/side_topology.json)
    when present, else rounded Voronoi windows. The released coat (PEBBLE) has none."""
    import json
    from shapely.geometry import Polygon as _P

    if PEBBLE:
        return []
    topo = OUT / "side_topology.json"
    if topo.exists():
        return [_P(c) for c in json.loads(topo.read_text())]
    from shapely.geometry import Point, Polygon, MultiPoint, box
    from shapely.ops import voronoi_diagram, unary_union

    hem = Polygon([(x, z + WIN_HEM) for x, z in zip(xs, zh)] + [(xs[-1], WIN_TOP), (xs[0], WIN_TOP)]).buffer(0)
    region = hem.intersection(box(J_X0 + 14, -50, J_X1 - 10, WIN_TOP))
    keep = unary_union([Point(x, z).buffer(WIN_PAD_R, 32) for x, z in screw_points()])
    keep = keep.union(unary_union([Point(x, 0).buffer(1) for x, _ in SWITCHES]))
    cells = voronoi_diagram(MultiPoint([Point(p) for p in WIN_SEEDS]), envelope=box(-300, -100, 300, 100))
    out = []
    for c in cells.geoms:
        w = c.intersection(region).difference(keep.buffer(WIN_RIB / 2))
        w = w.buffer(-WIN_RIB / 2 - WIN_ROUND, join_style=1).buffer(WIN_ROUND, join_style=1)
        for g in getattr(w, "geoms", [w]):
            if g.area > 25:
                out.append(g)
    return out


def _prism_xy(poly, z0, z1):
    """Extrude a shapely polygon given in the x-y plane between z0 and z1."""
    from shapely.geometry import Polygon

    polys = [poly] if isinstance(poly, Polygon) else list(poly.geoms)
    out = []
    for pp in polys:
        m = trimesh.creation.extrude_polygon(pp, z1 - z0)
        m.apply_translation([0, 0, z0])
        out.append(m)
    return trimesh.util.concatenate(out) if len(out) > 1 else out[0]


def build_jacket() -> trimesh.Trimesh:
    import manifold3d  # noqa: F401

    outer = _loft()
    big = 400.0
    outer = trimesh.boolean.intersection([outer, _box(-big, big, -J_FLAT, J_FLAT, -big, big)], engine="manifold")
    inner = _loft(J_WALL, J_WALL, x0=J_X0 + J_WALL, x1=J_X1 - J_WALL)
    shell = trimesh.boolean.difference([outer, inner], engine="manifold")
    shell = trimesh.boolean.intersection([shell, _box(-big, big, -big, big, J_ZB, big)], engine="manifold")
    # collar: a raised soft band round the neck end of the waist
    collar = _loft(-1.6, -1.6, nx=24, x0=NECK_SLOT_X - 1.0, x1=NECK_SLOT_X + 7.0)
    collar_in = _loft(0.5, 0.5, nx=24, x0=NECK_SLOT_X - 2.0, x1=NECK_SLOT_X + 8.0)
    collar = trimesh.boolean.difference([collar, collar_in], engine="manifold")
    collar = trimesh.boolean.intersection([collar, _box(-big, big, -big, big, J_ZB + 6, big)], engine="manifold")
    solids = [shell, collar]
    holes = []
    for side in (1, -1):
        sy = lambda a, b: tuple(sorted((side * a, side * b)))
        for x, z in screw_points():
            solids.append(_cyl_y(x, z, BOSS_D, *sy(SEAT_Y, CHEEK_IN + 0.3)))
            solids.append(_cyl_y(x, z, 9.0, *sy(PAD_Y, J_FLAT - 0.4)))  # pad: from the shell side out into the jacket wall
            holes.append(_cyl_y(x, z, HOLE_D, *sy(SEAT_Y - 1, 60)))
            holes.append(_cyl_y(x, z, HEAD_CBORE, *sy(SEAT_OUT, 60)))
    # keep-outs: duck shells (+0.4 mm), neck slot, power buttons
    holes.append(_box(NECK_SLOT_X, big, -NECK_SLOT_Y, NECK_SLOT_Y, 0, big))
    for x, y in SWITCHES:
        c = trimesh.creation.cylinder(radius=SWITCH_D / 2, height=40, sections=48)
        c.apply_translation([x, y, 40])
        holes.append(c)
    # carry handle: a rim under the back around an oval hole into the gap between the ducks
    from shapely.geometry import Point
    from shapely import affinity
    hx, hl, hw, rim = HANDLE
    oval = affinity.scale(Point(hx, 0).buffer(1.0, 64), hl, hw)
    ring = oval.buffer(rim).difference(oval)
    ring_m = _prism_xy(ring, 15.0, 60.0)
    solids.append(trimesh.boolean.intersection([ring_m, outer], engine="manifold"))
    holes.append(_prism_xy(oval, 10.0, 60.0))
    # hem: soft arches over the four hips
    xs, zh = hem_curve()
    hem = [(x, z) for x, z in zip(xs, zh)] + [(xs[-1], -60.0), (xs[0], -60.0)]
    holes.append(_prism(hem, -big, big))
    # sculpted side windows: an organic lattice of rounded openings, kept clear of the screw pads
    for side in (1, -1):
        for w in side_windows(xs, zh):
            holes += _poly_prism(w, *sorted((side * (J_FLAT - 6.0), side * (J_FLAT + 1))))
    part = trimesh.boolean.union(solids, engine="manifold")
    part = trimesh.boolean.intersection([part, _box(-big, big, -J_FLAT, J_FLAT, -big, big)], engine="manifold")
    part = trimesh.boolean.difference([part] + holes, engine="manifold")
    return part

def build_coat() -> trimesh.Trimesh:
    """v9: the SDF coat (coat.py) plus the screw bosses and holes."""
    import manifold3d  # noqa: F401
    from microdog.robot import coat

    shell = coat.mesh()
    solids, holes = [shell], []
    for side in (1, -1):
        sy = lambda a, b: tuple(sorted((side * a, side * b)))
        for x, z in screw_points():
            flush = x < -100  # v11: rear-most screws are countersunk flush so the thigh clears
            wy = coat.FLUSH_Y - 0.01 if flush else coat.wall_y(x, z, side) + 1.0
            seat = SEAT_Y + GRIP_ADD
            solids.append(_cyl_y(x, z, BOSS_D, *sy(SEAT_Y, CHEEK_IN + 0.3)))
            solids.append(_cyl_y(x, z, 9.0, *sy(PAD_Y, wy)))
            holes.append(_cyl_y(x, z, HOLE_D, *sy(SEAT_Y - 1, 60)))
            if flush:  # flat-head screw, head flush with the pad face
                holes.append(_csink_y(x, z, side, coat.FLUSH_Y))
            else:
                holes.append(_cyl_y(x, z, HEAD_CBORE, *sy(seat, 60)))
    part = trimesh.boolean.union(solids, engine="manifold")
    return trimesh.boolean.difference([part] + holes, engine="manifold")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rails = build_rails()
    bf = trimesh.util.concatenate(list(rails.values()))
    if len(bf.faces) > 190000:  # MuJoCo reads at most 200k faces: decimate the sim/visual copy only
        bf = bf.simplify_quadric_decimation(face_count=180000)
    bf.export(OUT / "spine_body_frame.stl")
    for name, m in rails.items():
        if STYLE == "coat":  # open hem down, as worn: supports only inside the coat and under the leg arches
            p = m.copy()
            p.apply_translation(-p.bounds[0])
        else:
            p = print_ready_side(m, 1 if name == "left" else -1) if STYLE in ("body", "jacket") else print_ready(m)
        p.export(OUT / f"spine_{name}.stl")
        e = p.extents
        print(f"spine_{name}.stl  {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} mm  {p.volume / 1000:.1f} cm3  "
              f"~{p.volume * PLA_KG_PER_MM3 * 1000:.0f} g PLA  closed solid={p.is_watertight}")
