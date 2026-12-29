"""MicroDog-specific MDP pieces (everything else is reused from mjlab / microduck)."""

from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg


def hold_joints_at_default(env, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg) -> None:
    """Reset event: point the servo targets of ``asset_cfg.joint_names`` at the
    default pose. Used for the neck/head: the policy does not drive them, so
    without this their target would be the 0 written by the scene reset."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    jids = torch.as_tensor(asset_cfg.joint_ids, device=env.device)
    rows = env_ids.long()[:, None]
    asset.data.joint_pos_target[rows, jids] = asset.data.default_joint_pos[rows, jids]


def track_lateral_velocity(env, std: float, command_name: str = "twist", min_cmd: float = 0.05,
                           asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Extra sideways tracking: exp(-(cmd_y - v_y)^2 / std^2), only while a sideways speed is commanded.
    (track_linear_velocity sums x and y errors, so a small y miss hides behind a good x; this one doesn't.)"""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vy = asset.data.root_link_lin_vel_b[:, 1]
    active = (cmd[:, 1].abs() > min_cmd).float()
    return active * torch.exp(-torch.square(cmd[:, 1] - vy) / std**2)


# ---------------------------------------------------------------------------
# v13: balanced + adaptive command sampling (walk-these-ways style curriculum over skills).
# Plain uniform sampling of (vx, vy, wz) almost never asks for a pure sideways step or a fast turn
# while walking, so each recipe tweak just moved the shortfall between directions. Here every
# resample picks a *skill bucket* that matches a review test, and buckets the policy tracks worst
# are drawn more often (50% equal share + 50% proportional to each bucket's tracking shortfall).
# Per-bucket tracking (achieved / commanded) is written to logs_live/bucket_tracking.csv.
import os as _os
import time as _time

from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly as _VCO, VelocityCommandCommandOnlyCfg as _VCOCfg
from dataclasses import dataclass as _dc

BUCKETS = ("forward", "backward", "sideways", "turn", "walk_turn", "mix")


class BalancedVelocityCommand(_VCO):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.bucket = torch.full((self.num_envs,), len(BUCKETS) - 1, dtype=torch.long, device=self.device)
        self.ratio_ema = torch.full((len(BUCKETS),), 0.5, device=self.device)  # achieved/commanded
        self._acc = torch.zeros(len(BUCKETS), device=self.device)
        self._cnt = torch.zeros(len(BUCKETS), device=self.device)
        self._n = 0
        self._log = getattr(cfg, "bucket_log", "")

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)  # base uniform (+ standing + turn-in-place); kept for "mix"
        n = len(env_ids)
        if n == 0:
            return
        short = (1.0 - self.ratio_ema[:-1]).clamp(0.05, 1.0)
        p = 0.5 / (len(BUCKETS) - 1) + 0.5 * short / short.sum()
        p = torch.cat([p * (1 - self.cfg.mix_frac), torch.tensor([self.cfg.mix_frac], device=self.device)])
        b = torch.multinomial(p, n, replacement=True)
        self.bucket[env_ids] = b
        c = self.vel_command_b
        U = lambda lo, hi: torch.empty(n, device=self.device).uniform_(min(lo, hi), max(lo, hi))  # run task: x range may be all positive
        sgn = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        (xlo, xhi), (_, yhi), (_, zhi) = self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z
        new = torch.zeros(n, 3, device=self.device)
        fwd, back, side = U(0.3 * xhi, xhi), U(xlo, 0.3 * xlo), sgn * U(0.4 * yhi, yhi)
        turn, wt_x, wt_z = sgn * U(0.4 * zhi, zhi), U(0.3 * xhi, xhi), sgn * U(0.25 * zhi, 0.8 * zhi)
        new[:, 0] = torch.where(b == 0, fwd, torch.where(b == 1, back, torch.where(b == 4, wt_x, 0.0)))
        new[:, 1] = torch.where(b == 2, side, 0.0)
        new[:, 2] = torch.where(b == 3, turn, torch.where(b == 4, wt_z, 0.0))
        keep = (b == len(BUCKETS) - 1) | self.is_standing_env[env_ids]
        c[env_ids] = torch.where(keep[:, None], c[env_ids], new)
        self.vel_command_w[env_ids] = c[env_ids]

    def _update_metrics(self):
        super()._update_metrics()
        v = torch.cat([self.robot.data.root_link_lin_vel_b[:, :2], self.robot.data.root_link_ang_vel_b[:, 2:3]], 1)
        c = self.vel_command_b
        axis = torch.tensor([0, 0, 1, 2, 2], device=self.device)  # walk_turn scored on its turn (the weak part)
        for k in range(len(BUCKETS) - 1):
            m = (self.bucket == k) & ~self.is_standing_env
            if not m.any():
                continue
            a = axis[k]
            r = (v[m, a] / c[m, a]).clamp(-0.5, 1.5)
            if k == 4:
                r = torch.minimum(r, (v[m, 0] / c[m, 0]).clamp(-0.5, 1.5))
            self._acc[k] += r.sum(); self._cnt[k] += m.sum()
        self._n += 1
        if self._n % 24 == 0:  # ~ one rollout
            ok = self._cnt > 0
            self.ratio_ema[:-1][ok[:-1]] = 0.9 * self.ratio_ema[:-1][ok[:-1]] + 0.1 * (self._acc / self._cnt.clamp(min=1))[:-1][ok[:-1]]
            self._acc.zero_(); self._cnt.zero_()
            if self._log and self._n % (24 * 25) == 0:
                _os.makedirs(_os.path.dirname(self._log), exist_ok=True)
                new = not _os.path.exists(self._log)
                with open(self._log, "a") as f:
                    if new:
                        f.write("time," + ",".join(BUCKETS[:-1]) + "\n")
                    f.write(_time.strftime("%H:%M:%S") + "," + ",".join(f"{x:.3f}" for x in self.ratio_ema[:-1].tolist()) + "\n")


@_dc(kw_only=True)
class BalancedVelocityCommandCfg(_VCOCfg):
    mix_frac: float = 0.25
    bucket_log: str = ""

    def build(self, env):
        return BalancedVelocityCommand(self, env)


def joint_speed_over_limit(env, limit: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Sum over joints of (|qd| - limit)^2 where above the limit (rad/s). v15 run: peak servo speed hit 105% of
    the XL330 no-load speed (17.8 rad/s), which the real servo cannot do."""
    qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return torch.square(torch.clamp(qd.abs() - limit, min=0.0)).sum(1)


def pair_sync(env, pairs=(("FL", "FR"), ("RL", "RR")), joints=("hip_pitch", "knee", "ankle"),
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Bounding: left and right legs of each pair move together. Joints are mirrored (left q = -right q for the same
    motion), so the cost is sum (q_left + q_right)^2 over the pair's sagittal joints."""
    r = env.scene[asset_cfg.name]
    if not hasattr(env, "_pair_sync_idx"):
        n = {nm: i for i, nm in enumerate(r.joint_names)}
        env._pair_sync_idx = torch.tensor([[n[f"{a}_{j}"], n[f"{b}_{j}"]] for a, b in pairs for j in joints], device=env.device)
    q = r.data.joint_pos - r.data.default_joint_pos
    i = env._pair_sync_idx
    return torch.square(q[:, i[:, 0]] + q[:, i[:, 1]]).sum(1)


# ---- coat touch penalty from the exact lookup table (microdog/robot/coat_table.py) ----
_COAT_TABLE = {}


def coat_touch(env, legs=("FL", "FR", "RL", "RR"), asset_name: str = "robot"):
    """Number of thighs (0..4) in a hip pose where the real thigh mesh touches the printed coat (with one cell margin)."""
    import numpy as np
    from microdog.robot.coat_table import N, OUT

    asset = env.scene[asset_name]
    if not _COAT_TABLE:
        z = np.load(OUT)
        names = list(asset.joint_names)
        for leg in legs:
            ids = [names.index(f"{leg}_{j}") for j in ("hip_yaw", "hip_roll", "hip_pitch")]
            _COAT_TABLE[leg] = (
                torch.as_tensor(z[leg], device=env.device),
                torch.tensor(ids, device=env.device),
                torch.as_tensor(z[leg + "_lo"], dtype=torch.float32, device=env.device),
                torch.as_tensor(z[leg + "_hi"], dtype=torch.float32, device=env.device),
                torch.tensor(N, device=env.device) - 1,
            )
    q = asset.data.joint_pos
    out = torch.zeros(q.shape[0], device=env.device)
    for leg in legs:
        T, ids, lo, hi, nm1 = _COAT_TABLE[leg]
        x = torch.nan_to_num((q[:, ids] - lo) / (hi - lo), nan=0.5)  # NaN state -> mid cell (no OOB index)
        idx = torch.round(x.clamp(0, 1) * nm1).long()
        out += T[idx[:, 0], idx[:, 1], idx[:, 2]].float()
    return out
