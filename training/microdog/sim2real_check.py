"""Sim-to-real gate every trained MicroDog policy must pass before we call it done.

A task metric (sat 24 deg, ran 1 m/s) only says the policy does the job in an
idealised sim. This module re-runs it the way the real robot will see the world
and watches for things that work in sim but not on hardware:

  real-world conditions (on during the check)
    - sensor noise, IMU mounting error, sensor lag, encoder offsets (obs corruption)
    - random pushes (as in training), friction / mass / centre-of-mass randomization
    - BAM servo model with random battery voltage (torque falls with speed + low battery)
  what is measured
    - falls
    - torque: % of time a servo is at >= 90 % of what it can give (no margin left)
      and RMS torque / stall torque (heat: XL330s overheat if held hard)
    - speed: peak joint speed vs the XL330's no-load speed
    - joint limits: % of time a joint sits within 0.03 rad of its end stop
    - jitter: mean step-to-step action change (buzzing servos, wear, heat)
    - self-collision: % of time any two robot parts touch
    - floor penetration: lowest foot more than 4 mm below the floor
    - actor inputs: only sensors the real robot has (no true velocity, contacts, ...)

Use: build the env from `harden(play_cfg, train_cfg)`, make a `Monitor(env)`, call
`monitor.step(action, terminated)` every control step and `monitor.report()` at the end.
"""

from __future__ import annotations

from copy import deepcopy

import torch

# rad/s: back-EMF no-load speed V / kt of the BAM-fitted XL330 (kt 0.366 V.s/rad) at the LOWEST
# battery voltage the sim samples (6.5 V). A policy that needs more only works on a full battery.
XL330_NO_LOAD_SPEED = 6.5 / 0.366
PRIVILEGED = ("base_lin_vel", "foot_", "height_scan", "contact", "air_time")

LIMITS = {  # pass thresholds
    "falls": 0,
    "torque_saturated_pct": 5.0,
    "torque_rms_frac": 0.5,
    "peak_speed_frac": 1.0,
    "near_top_speed_pct": 2.0,
    "joint_at_limit_pct": 5.0,
    "self_collision_pct": 1.0,
    "floor_penetration_mm": 4.0,
    "coat_touch_pct": 0.5,  # real printed coat mesh (coat_check), sampled envs/steps; sim boxes can't see the thighs
}
COAT_EVERY, COAT_ENVS = 4, 8


def harden(play_cfg, train_cfg):
    """Play config with the training-time real-world effects switched back on."""
    cfg = play_cfg
    cfg.observations["actor"].enable_corruption = True
    if "push_robot" in train_cfg.events:
        cfg.events["push_robot"] = deepcopy(train_cfg.events["push_robot"])
    return cfg


def actor_inputs_ok(cfg) -> tuple[bool, list[str]]:
    names = list(cfg.observations["actor"].terms.keys())
    bad = [n for n in names if any(p in n for p in PRIVILEGED)]
    return not bad, names


class Monitor:
    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        m = env.sim.mj_model
        self.limit = torch.tensor(abs(m.actuator_forcerange[:, 1]), device=env.device, dtype=torch.float32)
        self.limit = torch.where(self.limit > 0, self.limit, torch.ones_like(self.limit))
        # servo joints only: passive wheels spin freely (no speed limit) and have no range (soft limits 0..0 read
        # as "always at the limit")
        self.servo = torch.tensor([("wheel" not in n and "passive" not in n) for n in self.robot.joint_names],
                                  device=env.device)
        jr = self.robot.data.soft_joint_pos_limits if hasattr(self.robot.data, "soft_joint_pos_limits") else None
        self.jlo, self.jhi = (jr[..., 0], jr[..., 1]) if jr is not None else (None, None)
        self.jl_per = torch.zeros(len(self.robot.joint_names), device=env.device)
        self.sc = env.scene["self_collision"] if "self_collision" in env.scene.sensors else None
        self.fh = env.scene["foot_height_scan"] if "foot_height_scan" in env.scene.sensors else None
        self.prev = None
        self.n = 0
        self.falls = 0
        self.acc = dict(sat=0.0, rms=0.0, jl=0.0, jit=0.0, sc=0.0, fast=0.0)
        self.peak_speed = 0.0
        self.pen = 0.0
        self.coat_n = self.coat_hit = 0
        self.coat_parts = {}
        try:
            import mujoco
            from microdog.robot.coat_check import coat_hits
            self._mj, self._coat = mujoco, coat_hits
            self._m = env.sim.mj_model
            self._d = mujoco.MjData(self._m)
        except Exception as e:  # noqa: BLE001
            print("coat check off:", e)
            self._coat = None

    def _coat_step(self):
        qpos = self.env.sim.data.qpos
        qpos = getattr(qpos, "_tensor", qpos)
        qpos = (qpos if torch.is_tensor(qpos) else torch.as_tensor(qpos))[:COAT_ENVS].detach().cpu().numpy()
        for q in qpos:
            self._d.qpos[:] = q
            self._mj.mj_kinematics(self._m, self._d)
            h = self._coat(self._m, self._d)
            self.coat_n += 1
            if h:
                self.coat_hit += 1
                for b in h:
                    self.coat_parts[b] = self.coat_parts.get(b, 0) + 1

    def step(self, action: torch.Tensor, terminated: torch.Tensor):
        f = self.robot.data.actuator_force.abs()
        frac = f / self.limit[: f.shape[1]]
        self.acc["sat"] += (frac >= 0.9).float().mean().item()
        self.acc["rms"] += frac.square().mean().item()
        qd = self.robot.data.joint_vel[:, self.servo]
        self.peak_speed = max(self.peak_speed, qd.abs().max().item())
        self.acc["fast"] += (qd.abs() > 0.8 * XL330_NO_LOAD_SPEED).float().mean().item()
        if self.jlo is not None:
            q = self.robot.data.joint_pos
            near = (((q - self.jlo) < 0.03) | ((self.jhi - q) < 0.03))
            self.jl_per += near.float().mean(0)
            self.acc["jl"] += near[:, self.servo].float().mean().item()
        if self.prev is not None:
            self.acc["jit"] += (action - self.prev).abs().mean().item()
        self.prev = action.clone()
        if self.sc is not None:
            found = self.sc.data.found
            self.acc["sc"] += (found.reshape(found.shape[0], -1) > 0).any(1).float().mean().item()
        if self.fh is not None:
            self.pen = max(self.pen, -self.fh.data.heights.min().item())
        self.falls += int(terminated.sum())
        if self._coat is not None and self.n % COAT_EVERY == 0:
            self._coat_step()
        self.n += 1

    def results(self) -> dict:
        n = max(self.n, 1)
        return {
            "falls": self.falls,
            "torque_saturated_pct": 100 * self.acc["sat"] / n,
            "torque_rms_frac": (self.acc["rms"] / n) ** 0.5,
            "peak_speed_frac": self.peak_speed / XL330_NO_LOAD_SPEED,
            "near_top_speed_pct": 100 * self.acc["fast"] / n,
            "joint_at_limit_pct": 100 * self.acc["jl"] / n,
            "action_jitter": self.acc["jit"] / n,
            "self_collision_pct": 100 * self.acc["sc"] / n,
            "floor_penetration_mm": 1000 * self.pen,
            "coat_touch_pct": 100 * self.coat_hit / max(self.coat_n, 1),
        }

    def report(self, cfg=None, title="sim-to-real check") -> bool:
        r = self.results()
        ok_all = True
        lines = [f"== {title} (noise, lag, IMU error, pushes, randomized physics, BAM servos ON) =="]
        for k, v in r.items():
            lim = LIMITS.get(k)
            ok = True if lim is None else v <= lim
            ok_all &= ok
            lim_s = "" if lim is None else f"(limit {lim})"
            lines.append(f"  {'PASS' if ok else 'FAIL'}  {k:22s} {v:8.3f} {lim_s}")
        if cfg is not None:
            ok, names = actor_inputs_ok(cfg)
            ok_all &= ok
            lines.append(f"  {'PASS' if ok else 'FAIL'}  actor inputs: {', '.join(names)}")
        if r["joint_at_limit_pct"] > 1.0:
            per = 100 * self.jl_per / max(self.n, 1)
            worst = sorted([(per[i].item(), n) for i, n in enumerate(self.robot.joint_names) if self.servo[i]], reverse=True)[:4]
            lines.append("        at-limit by joint: " + ", ".join(f"{n} {v:.0f}%" for v, n in worst))
        if self.coat_parts:
            lines.append("        coat touched by: " + ", ".join(f"{b} {100 * k / max(self.coat_n, 1):.1f}%" for b, k in
                                                          sorted(self.coat_parts.items(), key=lambda x: -x[1])[:4]))
        lines.append(f"  => {'PASS' if ok_all else 'FAIL'}")
        print("\n".join(lines))
        return ok_all
