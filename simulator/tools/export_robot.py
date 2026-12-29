"""Turn a compiled MuJoCo training scene into the small files the browser needs.

  scene.xml     physics only: bodies, joints, motors, the collision shapes (meshes replaced by their convex hulls)
  body_full.glb what you see, at full detail: one node per body and colour, coordinates in the body frame
                (tools/simplify.mjs turns it into the small body.glb)
  *.onnx        the trained policies, with the input normalisation baked in

Usage: python tools/export_robot.py SCENE.xml SCENE.mjb OUT_DIR name=policy.pt [name=policy.pt ...]
SCENE.xml is `env.scene.spec.to_xml()`, SCENE.mjb the same model compiled (it holds the mesh data).
"""
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path

import mujoco, numpy as np, trimesh

def mesh_of(m, i):
    v0, f0 = m.mesh_vertadr[i], m.mesh_faceadr[i]
    v = m.mesh_vert[v0:v0 + m.mesh_vertnum[i]]
    f = m.mesh_face[f0:f0 + m.mesh_facenum[i]]
    return trimesh.Trimesh(v, f, process=True)


def rot(q):
    r = np.zeros(9); mujoco.mju_quat2Mat(r, q); return r.reshape(3, 3)


def visual(m, out):
    cache, groups = {}, {}
    for g in range(m.ngeom):
        i = m.geom_dataid[g]
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2: continue
        if i not in cache: cache[i] = mesh_of(m, i)
        t = cache[i]; mat = m.geom_matid[g]
        c = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
        body = m.body(m.geom_bodyid[g]).name.split("/")[-1]
        groups.setdefault((body, tuple(int(round(255 * x)) for x in c)), []).append((t.vertices @ rot(m.geom_quat[g]).T + m.geom_pos[g], t.faces))
    s = trimesh.Scene(); n = 0
    for (body, c), parts in groups.items():
        off, V, F = 0, [], []
        for v, f in parts: V.append(v); F.append(f + off); off += len(v)
        t = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False); n += len(t.faces)
        t.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=list(c), roughnessFactor=.55, metallicFactor=0.))
        s.add_geometry(t, geom_name=f"{body}:{'%02x%02x%02x' % c[:3]}", node_name=f"{body}:{'%02x%02x%02x' % c[:3]}")
    (out / "body_full.glb").write_bytes(trimesh.exchange.gltf.export_glb(s, include_normals=False)); print("body_full.glb faces", n, "- now run: node tools/simplify.mjs", out / "body_full.glb", out / "body.glb")


def physics(m, xml, out):
    r = ET.parse(xml).getroot(); used = {}
    for k in ("visual", "statistic", "keyframe", "sensor"):
        for e in r.findall(k): r.remove(e)
    for body in r.iter("body"):
        for g in list(body.findall("geom")):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g.get("name", "")) if g.get("name") else -1
            if gid < 0 or (m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0): body.remove(g); continue
            if g.get("material"): del g.attrib["material"]
            if g.get("mesh"): used[g.get("mesh")] = m.geom_dataid[gid]
    root = r.find("default")
    for e in list(root):
        if not e.get("class"): root.remove(e)  # attach() leaves an empty nameless class that MuJoCo refuses to read back
    asset = r.find("asset")
    for e in list(asset): asset.remove(e)
    for name, i in used.items():
        # The solver only ever uses a mesh's convex hull, so shipping the hull changes nothing in the physics.
        h = mesh_of(m, i).convex_hull; v = h.vertices @ rot(m.mesh_quat[i]).T + m.mesh_pos[i]
        ET.SubElement(asset, "mesh", name=name, vertex=" ".join("%.6g" % x for x in v.ravel()))
    w = r.find("worldbody")
    for e in list(w):
        if e.tag in ("site", "light"): w.remove(e)
    o = r.find("option") if r.find("option") is not None else ET.SubElement(r, "option")
    for k in ("timestep", "impratio", "tolerance"): o.set(k, repr(float(getattr(m.opt, k))))
    o.set("cone", "elliptic" if m.opt.cone else "pyramidal"); o.set("integrator", ["Euler", "RK4", "implicit", "implicitfast"][m.opt.integrator])
    o.set("iterations", str(m.opt.iterations)); o.set("ls_iterations", str(m.opt.ls_iterations))
    s = ET.SubElement(r, "sensor"); ET.SubElement(s, "gyro", name="gyro", site="robot/imu")
    ET.indent(r); txt = ET.tostring(r, encoding="unicode"); (out / "scene.xml").write_text(txt)
    n = mujoco.MjModel.from_xml_string(txt)
    for k in ("body_mass", "body_inertia", "body_ipos", "dof_armature", "jnt_range", "actuator_forcerange", "dof_solref", "dof_solimp", "qpos0", "jnt_stiffness"):
        assert np.allclose(getattr(n, k), getattr(m, k), atol=1e-5), k
    gid = [m.geom(n.geom(i).name).id for i in range(n.ngeom)]
    for k in ("geom_friction", "geom_condim", "geom_solref", "geom_solimp", "geom_contype", "geom_conaffinity", "geom_priority", "geom_margin"):
        assert np.allclose(getattr(n, k), getattr(m, k)[gid]), k
    d, e = mujoco.MjData(m), mujoco.MjData(n)  # the same shapes in the same places: compare extreme points of every hull
    mujoco.mj_kinematics(m, d); mujoco.mj_kinematics(n, e); worst = 0.
    for i, g in enumerate(gid):
        if n.geom_type[i] != 7: assert np.allclose(d.geom_xpos[g], e.geom_xpos[i], atol=1e-6); continue
        P = [np.asarray(x.mesh_vert[x.mesh_vertadr[k]:x.mesh_vertadr[k] + x.mesh_vertnum[k]]) @ y.geom_xmat[j].reshape(3, 3).T + y.geom_xpos[j]
             for x, y, j, k in ((m, d, g, m.geom_dataid[g]), (n, e, i, n.geom_dataid[i]))]
        dirs = np.random.default_rng(0).normal(size=(200, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        worst = max(worst, np.abs((P[0] @ dirs.T).max(0) - (P[1] @ dirs.T).max(0)).max())
    print(f"scene.xml {len(txt)//1024} KB, nq {n.nq} nv {n.nv} nu {n.nu}, hull mismatch {1000*worst:.4f} mm"); assert worst < 2e-5


def policy(name, pt, out):
    import torch, onnxruntime as ort
    sd = torch.load(pt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]; ids = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith("weight"))
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.register_buffer("m", mean); s.register_buffer("s", std + 1e-2); L = []
            for i in ids:
                w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]; l = torch.nn.Linear(w.shape[1], w.shape[0]); l.weight.data, l.bias.data = w.clone(), b.clone(); L += [l, torch.nn.ELU()]
            s.net = torch.nn.Sequential(*L[:-1])
        def forward(s, obs): return s.net((obs - s.m) / s.s)
    net = Net().eval(); f = out / f"{name}.onnx"
    torch.onnx.export(net, (torch.zeros(1, mean.shape[-1]),), str(f), input_names=["obs"], output_names=["actions"], dynamo=False, opset_version=17)
    o = mean + (std + .01) * torch.randn(256, mean.shape[-1]); s = ort.InferenceSession(str(f))
    err = max(np.abs(s.run(None, {"obs": x[None].numpy()})[0] - net(x[None]).detach().numpy()).max() for x in o)
    print(f"{f.name}: {mean.shape[-1]} inputs, {f.stat().st_size//1024} KB, max difference to PyTorch {err:.2e}"); assert err < 1e-3


if __name__ == "__main__":
    xml, mjb, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_binary_path(mjb)
    physics(m, xml, out)
    for a in sys.argv[4:]: policy(*a.split("=", 1), out)
    visual(m, out)
