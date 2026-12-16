"""Actor-critic over entity sets: per-type encoders, masked max+mean pooling, shared trunk, multi-discrete heads."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


def mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods += [nn.Linear(d, o), nn.SiLU()]
    return nn.Sequential(*mods)


class SetEncoder(nn.Module):
    def __init__(self, feat: int, hidden: int):
        super().__init__()
        self.net = mlp(feat, hidden, hidden)
        self.out_dim = 2 * hidden
        # Checkpoints saved before the fix had an empty-set bug (max pool returned -1e4, drowning every other input
        # after the LayerNorm). They keep that behaviour when loaded so old runs replay exactly as they trained.
        self.legacy = False

    def forward(self, x):  # x [B, K, F], feature 0 = present mask
        mask = x[..., :1]
        h = self.net(x) * mask
        n = mask.sum(1)
        mean = h.sum(1) / n.clamp(min=1)
        mx = (h - (1 - mask) * 1e4).max(1).values
        present = (n.clamp(min=1) if self.legacy else n) > 0.5
        mx = mx * present.float()                     # empty set -> zeros, not -1e4
        return torch.cat([mean, mx], -1)


class Body(nn.Module):
    """Encodes one observation into a feature vector (self MLP + one pooled set encoder per entity type)."""

    def __init__(self, layout: dict, hidden: int, ent_hidden: int):
        super().__init__()
        self.self_dim = layout["self"]
        self.sets = [("tanks", *layout["tanks"]), ("proj", *layout["proj"]), ("shapes", *layout["shapes"])]
        self.enc = nn.ModuleDict({name: SetEncoder(f, ent_hidden) for name, _, f in self.sets})
        self.self_enc = mlp(self.self_dim, hidden, hidden)
        trunk_in = hidden + sum(e.out_dim for e in self.enc.values())
        self.norm = nn.LayerNorm(trunk_in)
        self.trunk = mlp(trunk_in, 2 * hidden, 2 * hidden, layers=2)
        self.out_norm = nn.LayerNorm(2 * hidden)
        self.out_dim = 2 * hidden

    def forward(self, obs):
        o = self.self_dim
        parts = [self.self_enc(obs[:, :o])]
        for name, k, f in self.sets:
            parts.append(self.enc[name](obs[:, o:o + k * f].reshape(-1, k, f)))
            o += k * f
        return self.out_norm(self.trunk(self.norm(torch.cat(parts, -1))))


class Policy(nn.Module):
    """Separate actor and critic bodies so value-loss gradients can't distort the policy features."""

    def __init__(self, layout: dict, n_move: int, n_aim: int, hidden: int = 256, ent_hidden: int = 128,
                 legacy_pool: bool = False, n_fire: int = 2):
        super().__init__()
        self.layout = layout
        self.actor = Body(layout, hidden, ent_hidden)
        self.critic = Body(layout, hidden, ent_hidden)
        d = self.actor.out_dim
        self.move = nn.Linear(d, n_move)
        self.aim = nn.Linear(d, n_aim)
        self.fire = nn.Linear(d, n_fire)   # 2 = off/on; 4 = off/left/right/both (Dual Barrel's two triggers)
        self.value = nn.Linear(self.critic.out_dim, 1)
        for head in (self.move, self.aim, self.fire):
            nn.init.orthogonal_(head.weight, 0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.value.weight, 1.0)
        nn.init.zeros_(self.value.bias)
        self.set_legacy_pool(legacy_pool)

    def set_legacy_pool(self, on: bool):
        for m in self.modules():
            if isinstance(m, SetEncoder):
                m.legacy = on

    def dists(self, h):
        return Categorical(logits=self.move(h)), Categorical(logits=self.aim(h)), Categorical(logits=self.fire(h))

    def act(self, obs, deterministic=False, with_value=True):
        ds = self.dists(self.actor(obs))
        a = torch.stack([d.probs.argmax(-1) if deterministic else d.sample() for d in ds], -1)
        logp = sum(d.log_prob(a[:, i]) for i, d in enumerate(ds))
        v = self.value(self.critic(obs)).squeeze(-1) if with_value else None
        return a, logp, v

    def evaluate(self, obs, a):
        ds = self.dists(self.actor(obs))
        logp = sum(d.log_prob(a[:, i]) for i, d in enumerate(ds))
        ent = sum(d.entropy() for d in ds)
        return logp, ent, self.value(self.critic(obs)).squeeze(-1)


# Observation version 2 appends a TANK_DESC_DIM class descriptor to every enemy-tank row (sim/src/Headless/Tanks.ts).
OBS_VERSION = 2
TANK_DESC_DIM = 10


def upgrade_checkpoint(ck: dict) -> dict:
    """Make an older checkpoint loadable on the current observation layout. New inputs get zero weights, so the
    upgraded network behaves exactly as before until training teaches it to use them."""
    if ck.get("obs_version", 1) >= OBS_VERSION:
        return ck
    ck = dict(ck)
    k, f = ck["layout"]["tanks"]
    ck["layout"] = {**ck["layout"], "tanks": [k, f + TANK_DESC_DIM]}
    sd = dict(ck["model"])
    for name, w in sd.items():
        if name.endswith("enc.tanks.net.0.weight") and w.shape[1] == f:
            sd[name] = torch.cat([w, torch.zeros(w.shape[0], TANK_DESC_DIM, dtype=w.dtype, device=w.device)], 1)
    ck["model"] = sd
    ck["obs_version"] = OBS_VERSION
    return ck
