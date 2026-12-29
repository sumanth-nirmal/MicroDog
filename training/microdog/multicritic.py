"""Multi-critic PPO for rsl_rl (APEX arXiv 2505.10022, ETH arXiv 2507.08656). Optional: no released policy was trained with it.

Rewards are split into groups (task = velocity/look tracking, style = everything else). The critic gets one
value head per group; GAE is computed per group, each group's advantage is normalised on its own, and the
policy uses the weighted sum. A big or noisy style term can then no longer drown the tracking signal.

Enable with   MICRODOG_MULTICRITIC="track_linear_velocity,track_angular_velocity,track_lateral_velocity,look_tracking"
and optional  MICRODOG_MC_WEIGHTS="1.0,0.5"   (task, style).
Warm starts from a single-critic checkpoint: the value head is copied to every group head; optimizer state
is reset (shapes changed). Saved checkpoints have a G-output critic; the actor is unchanged (deploy as usual).
"""
from __future__ import annotations

import os

import torch
from torch import nn

TASK_TERMS = [t for t in os.environ.get("MICRODOG_MULTICRITIC", "").split(",") if t]
W = torch.tensor([float(x) for x in os.environ.get("MICRODOG_MC_WEIGHTS", "1.0,0.5").split(",")])
G = 2
_GROUP_REWARD: dict = {}

# ---- reward manager: also keep per-group step rewards
from mjlab.managers.reward_manager import RewardManager

_orig_compute = RewardManager.compute


def _compute(self, dt):
    out = _orig_compute(self, dt)
    if not hasattr(self, "_mc_mask"):
        names = list(self._term_names)
        missing = [t for t in TASK_TERMS if t not in names]
        assert not missing, f"multicritic: unknown reward terms {missing}"
        self._mc_mask = torch.tensor([n in TASK_TERMS for n in names], device=out.device)
        print(f"[multicritic] task group: {[n for n in names if n in TASK_TERMS]}; style group: {[n for n in names if n not in TASK_TERMS]}")
    scale = dt if self._scale_by_dt else 1.0
    sr = self._step_reward * scale
    task = (sr * self._mc_mask).sum(1)
    _GROUP_REWARD["r"] = torch.stack([task, out - task], 1)  # style = total - task (keeps any extra terms)
    return out


RewardManager.compute = _compute

# ---- storage: rewards / values / returns are (T, N, G)
from rsl_rl.storage.rollout_storage import RolloutStorage

_orig_add = RolloutStorage.add_transition


def _add(self, t):
    if self.rewards.shape[-1] == 1:
        return _orig_add(self, t)
    step, r = self.step, t.rewards
    t.rewards = r[:, :1]
    _orig_add(self, t)
    self.rewards[step].copy_(r)


RolloutStorage.add_transition = _add

# ---- PPO
from rsl_rl.algorithms.ppo import PPO

_orig_init, _orig_load, _orig_pes = PPO.__init__, PPO.load, PPO.process_env_step


def _last_linear(critic) -> tuple[nn.Sequential, int]:
    seq = critic.mlp
    idx = max(i for i, m in enumerate(seq) if isinstance(m, nn.Linear))
    return seq, idx


def _init(self, actor, critic, storage, *a, **k):
    seq, i = _last_linear(critic)
    old = seq[i]
    new = nn.Linear(old.in_features, G)
    with torch.no_grad():
        new.weight.copy_(old.weight.repeat(G, 1)); new.bias.copy_(old.bias.repeat(G))
    seq[i] = new
    T, N = storage.rewards.shape[:2]
    for name in ("rewards", "values", "returns"):
        setattr(storage, name, torch.zeros(T, N, G, device=storage.rewards.device))
    _orig_init(self, actor, critic, storage, *a, **k)
    assert not self.normalize_advantage_per_mini_batch
    print(f"[multicritic] critic heads={G}, advantage weights task/style={W.tolist()}")


def _load(self, loaded, load_cfg, strict):
    sd = loaded["critic_state_dict"]
    seq, i = _last_linear(self.critic)
    keys = [k for k in sd if k.endswith(f"mlp.{i}.weight") or k.endswith(f"mlp.{i}.bias")]
    fresh_opt = False
    for k in keys:
        if sd[k].shape[0] == 1:
            sd[k] = sd[k].repeat(G, *([1] * (sd[k].dim() - 1))); fresh_opt = True
    if fresh_opt:
        load_cfg = dict(load_cfg or {"actor": True, "critic": True, "optimizer": True, "iteration": True, "rnd": True})
        load_cfg["optimizer"] = False
        print("[multicritic] warm start from single-critic checkpoint: value head copied to both groups, optimizer reset")
    return _orig_load(self, loaded, load_cfg, strict)


def _pes(self, obs, rewards, dones, extras):
    return _orig_pes(self, obs, _GROUP_REWARD["r"].to(self.device), dones, extras)


def _compute_returns(self, obs):
    st = self.storage
    last_values = self.critic(obs).detach()
    adv = 0
    for step in reversed(range(st.num_transitions_per_env)):
        nv = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
        nt = 1.0 - st.dones[step].float()
        delta = st.rewards[step] + nt * self.gamma * nv - st.values[step]
        adv = delta + nt * self.gamma * self.lam * adv
        st.returns[step] = adv + st.values[step]
    a = st.returns - st.values  # (T, N, G)
    a = (a - a.mean((0, 1))) / (a.std((0, 1)) + 1e-8)
    st.advantages = (a * W.to(a.device)).sum(-1, keepdim=True)


PPO.__init__, PPO.load, PPO.process_env_step, PPO.compute_returns = _init, _load, _pes, _compute_returns
print(f"[multicritic] active: task terms {TASK_TERMS}")
