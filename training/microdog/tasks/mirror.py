"""Left/right mirror of the MicroDog-Kick observations and actions, for rsl_rl's mirror loss: the policy must do on
the left what it does on the right. Leg joints: mirrored = the other side's joint with the opposite sign."""
import torch
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

LEG = [(i, 5 * s + k) for i, (s, k) in enumerate((s, k) for s in (1, 0, 3, 2) for k in range(5))]  # FL<->FR, RL<->RR, 5 joints each
HEAD = [1., 1., -1., -1.]  # neck pitch, head pitch, head yaw, head roll


def _joints(n): return [j for _, j in LEG] + list(range(20, n)), [-1.] * 20 + HEAD + [1.] * (n - 24)  # + mouth


def _table(name, n):  # source column and sign of every column of one term
    r = list(range(n))
    if name in ("joint_pos", "joint_vel", "actions"): return _joints(n)
    if name in ("foot_height", "foot_air_time", "foot_contact"): return [1, 0, 3, 2], [1.] * 4
    if name == "foot_contact_forces": return [3 * f + k for f in (1, 0, 3, 2) for k in range(3)], [1., -1., 1.] * 4  # critic only
    return {"base_ang_vel": (r, [-1., 1., -1.]), "base_lin_vel": (r, [1., -1., 1.]), "projected_gravity": (r, [1., -1., 1.]), "command": (r, [1., -1., -1.]), "head_command": (r, HEAD),
            "ball": ([0, 1, 2, 3, 4, 6, 5], [1., -1., 1., 1., -1., 1., 1.]), "heading_err": (r, [-1.]), "kick": (r, [-1., 1., 1., -1., -1.])}[name]


_T = {}
def tables(env, g):
    if g not in _T:
        om = env.observation_manager; P, S, at = [], [], 0
        for name, dim in zip(om.active_terms[g], om.group_obs_term_dim[g]):
            n = int(torch.tensor(dim).prod()); p, s = _table(name, n); assert len(p) == len(s) == n, name; P += [at + i for i in p]; S += s; at += n
        _T[g] = torch.tensor(P, device=env.device), torch.tensor(S, device=env.device)
    return _T[g]


def mirror_obs(env, x, g): p, s = tables(env, g); return x[:, p] * s
def mirror_act(a): p, s = _joints(a.shape[1]); return a[:, p] * torch.tensor(s, device=a.device)


@torch.no_grad()
def augment(obs=None, actions=None, env=None, **_):
    """rsl_rl: original batch first, then the mirrored one"""
    e = getattr(env, "unwrapped", env); o = a = None
    if obs is not None:
        o = torch.cat([obs, obs.clone()], 0); n = obs.batch_size[0]
        for g in obs.keys(): o[g][n:] = mirror_obs(e, obs[g], g)
    if actions is not None: a = torch.cat([actions, mirror_act(actions)], 0)
    return o, a


def ppo_cfg(base, coeff):
    return PpoWithSymmetryCfg(**{k: v for k, v in vars(base).items()}, symmetry_cfg={"use_data_augmentation": False, "use_mirror_loss": True, "mirror_loss_coeff": coeff, "data_augmentation_func": "microdog.tasks.mirror:augment"})
