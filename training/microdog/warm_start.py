"""Warm start a new MicroDog task from a trained checkpoint of another task.

    python -m microdog.warm_start --from <walk model.pt> --task MicroDog-Pick --out <new.pt>

The new task's observations are the old ones plus extra terms (trick or fetch
command), and maybe one more action (the beak). Every old weight is copied to
the input/output it was trained for, matched by observation-term name; the new
inputs get zero weights (and a neutral normalizer), the new outputs zero
weights, so the warm-started policy starts out doing exactly what the old one
did (stand / walk) and only learns the new parts. Adam moments are dropped.

Train with:  MICRODUCK_WARM_START=1 ... train <task> --agent.resume True
             --agent.load-run <dir of --out> --agent.load-checkpoint <name of --out>
(MICRODUCK_WARM_START=1 restarts the curricula at iteration 0.)
"""

from __future__ import annotations

import argparse

import torch


def obs_layout(task: str, play: bool = False) -> tuple[dict, int]:
    """{group: [(term, dim), ...]} and the action dim, from a 2-env instance of the task."""
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    import microdog.tasks  # noqa: F401

    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
    om = env.observation_manager
    out = {}
    for grp in ("actor", "critic"):
        names = om.active_terms[grp]
        dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim[grp]]
        out[grp] = list(zip(names, dims))
    adim = env.action_manager.total_action_dim
    act_names = env.action_manager.get_term("joint_pos")._joint_names if hasattr(
        env.action_manager.get_term("joint_pos"), "_joint_names") else None
    env.close()
    return out, adim, act_names


def col_map(old: list, new: list, drop: bool = False) -> list[int]:
    """New column index of every old column (terms matched by name, in order)."""
    start, pos = 0, {}
    for name, dim in new:
        pos[name] = (start, dim)
        start += dim
    idx = []
    for name, dim in old:
        s, d = pos[name]
        if d == dim:
            idx += list(range(s, s + d))
        elif name in ("actions",):  # one more action: old ones keep their place
            idx += list(range(s, s + dim))
        elif drop:  # critic only: a term whose width changed (e.g. 4 feet -> 2) restarts from zero weights
            idx += [-1] * dim
            print(f"  {name}: {dim} -> {d} columns, old weights dropped")
        else:
            raise ValueError(f"term {name}: {dim} -> {d} columns, no rule")
    return idx, start


def extend(sd: dict, idx: list[int], n_in: int, n_out: int | None) -> dict:
    sd = dict(sd)
    w = sd["mlp.0.weight"]
    keep = [i for i, j in enumerate(idx) if j >= 0]
    idx = [idx[i] for i in keep]
    nw = torch.zeros(w.shape[0], n_in, dtype=w.dtype)
    nw[:, idx] = w[:, keep]
    sd["mlp.0.weight"] = nw
    for k, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
        old = sd[k]
        new = torch.full((1, n_in), fill, dtype=old.dtype)
        new[:, idx] = old[:, keep]
        sd[k] = new
    last = max(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    if n_out is not None and sd[f"mlp.{last}.weight"].shape[0] != n_out:
        w, b = sd[f"mlp.{last}.weight"], sd[f"mlp.{last}.bias"]
        nw = torch.zeros(n_out, w.shape[1], dtype=w.dtype)
        nb = torch.zeros(n_out, dtype=b.dtype)
        nw[: w.shape[0]], nb[: b.shape[0]] = w, b
        sd[f"mlp.{last}.weight"], sd[f"mlp.{last}.bias"] = nw, nb
        if "distribution.std_param" in sd:
            s = sd["distribution.std_param"]
            ns = torch.full((n_out,), float(s.mean()), dtype=s.dtype)
            ns[: s.shape[0]] = s
            sd["distribution.std_param"] = ns
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--from-task", default="MicroDog-Walk")
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--std", type=float, default=0.5,
                    help="exploration std to restart from (a trained walker is down at ~0.2, too little to find new tricks)")
    ap.add_argument("--std-max", type=float, default=9.0, help="also lower the exploration std to at most this")
    a = ap.parse_args()

    old, old_adim, _ = obs_layout(a.from_task)
    new, new_adim, _ = obs_layout(a.task)
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    out = {"iter": 0, "infos": ck.get("infos")}
    for grp, key, n_out in (("actor", "actor_state_dict", new_adim), ("critic", "critic_state_dict", None)):
        idx, n_in = col_map(old[grp], new[grp], drop=(grp == "critic"))
        out[key] = extend(ck[key], idx, n_in, n_out)
        print(f"{grp}: {sum(i >= 0 for i in idx)} -> {n_in} inputs" + (f", {old_adim} -> {n_out} outputs" if n_out else ""))
    out["actor_state_dict"]["distribution.std_param"] = torch.clamp(out["actor_state_dict"]["distribution.std_param"], min=a.std, max=a.std_max)
    opt = ck["optimizer_state_dict"]
    out["optimizer_state_dict"] = {"state": {}, "param_groups": opt["param_groups"]}
    torch.save(out, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
