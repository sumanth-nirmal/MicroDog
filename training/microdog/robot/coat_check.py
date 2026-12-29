"""Exact coat clearance: does any moving part's real mesh touch the printed coat (print/spine_body_frame.stl)?
Surface voxels at 0.6 mm: a mesh point inside one is within ~0.5 mm of the coat = touching.
    hits = coat_hits(m, d)   # {body name: number of touching surface points}, after mj_forward"""
from __future__ import annotations

import re

import mujoco
import numpy as np
import trimesh

from microdog.robot import spine as _sp

PITCH = 0.6
_vox = trimesh.load(_sp.OUT / "spine_body_frame.stl").voxelized(pitch=PITCH)
_idx = np.argwhere(_vox.matrix)
_ORIGIN = _vox.translation
GRID = np.zeros(np.array(_vox.matrix.shape) + 2, bool)
GRID[tuple((_idx + 1).T)] = True
MOVING = re.compile(r"^(FL|FR|RL|RR)_|^head_")
_pts = {}


def _geom_points(m, g):
    if (id(m), g) not in _pts:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        tm = trimesh.Trimesh(v, f, process=False)
        _pts[(id(m), g)] = np.vstack([v, tm.sample(max(400, int(tm.area * 4e5)))])
    return _pts[(id(m), g)]


def _torso_id(m):
    if ("t", id(m)) not in _pts:
        _pts[("t", id(m))] = next(i for i in range(m.nbody) if m.body(i).name.split("/")[-1] == "torso")
    return _pts[("t", id(m))]


def coat_hits(m, d, min_pts=3):
    tid = _torso_id(m)
    Rt, pt = d.xmat[tid].reshape(3, 3), d.xpos[tid]
    hits = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        b = m.body(m.geom_bodyid[g]).name.split("/")[-1]  # scenes prefix the robot ("robot/FL_...")
        if not MOVING.search(b):
            continue
        P = _geom_points(m, g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        ijk = np.round(((P - pt) @ Rt * 1000.0 - _ORIGIN) / PITCH).astype(np.int64) + 1
        ok = np.all((ijk >= 0) & (ijk < GRID.shape), axis=1)
        n = int(GRID[tuple(ijk[ok].T)].sum())
        if n >= min_pts:
            hits[b] = hits.get(b, 0) + n
    return hits
