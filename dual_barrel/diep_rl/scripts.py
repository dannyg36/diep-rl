"""Scripted strategies for the agent's tank (Dual Barrel here), and a tester that plays them against bot classes under scoreboard conditions.

A strategy is a handful of numbers (preferred range, strafing, dodging, lead aim, ...). `script_actions` turns a
batch of observations plus one strategy per state into [move, aim, fire] actions, on CPU or GPU, so train.py can use
the best strategy per class as a teacher.

    python -m diep_rl.scripts --opponent "Auto Gunner" Factory Battleship "Penta Shot" Overtrapper Triplet \\
        --per-class 60 --baseline models/final_latest.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict

import numpy as np
import torch

# Strategy parameters, in this column order:
#   r       preferred distance to the enemy (units); 0 = charge straight in
#   band    dead zone around r where it neither closes in nor backs off
#   strafe  0 = no sideways movement, 1 = circle the enemy (switching direction every `period` steps)
#   period  steps between strafe direction switches (one step = 2 ticks)
#   dodge   1 = step out of the path of shots about to hit (bullets and drones)
#   tmax    dodge only shots arriving within this many ticks
#   mmax    ...and passing closer than this to our hull (units)
#   lead    1 = aim where the enemy will be when the bullet gets there, 0 = straight at it
#   firemax only fire when the enemy is closer than this (units)
PARAMS = ["r", "band", "strafe", "period", "dodge", "tmax", "mmax", "lead", "firemax"]
BASE = dict(r=800, band=150, strafe=1, period=40, dodge=1, tmax=20, mmax=40, lead=1, firemax=1600)

STRATEGIES = {
    "charge":        dict(r=0, strafe=0, dodge=0),
    "charge_dodge":  dict(r=0, strafe=0, dodge=1),
    "hold500":       dict(r=500, strafe=0, dodge=0),
    "orbit500":      dict(r=500, dodge=0),
    "orbit500_d":    dict(r=500),
    "orbit800":      dict(r=800, dodge=0),
    "orbit800_d":    dict(r=800),
    "orbit1100_d":   dict(r=1100),
    "orbit1400_d":   dict(r=1400),
    "orbit800_dwide": dict(r=800, tmax=30, mmax=80),
    "orbit1100_dwide": dict(r=1100, tmax=30, mmax=80),
    "hold1100_d":    dict(r=1100, strafe=0),
    "orbit800_nolead": dict(r=800, lead=0),
}

BULLET_SPEED = 41.0   # units per tick: Dual Barrel pellets at 7 bullet-speed points, (20 + 3*7) * 1.0 (only used for lead)
POS, VEL = 1000.0, 30.0


def strategy_vector(name_or_dict) -> list[float]:
    d = dict(BASE, **(STRATEGIES[name_or_dict] if isinstance(name_or_dict, str) else name_or_dict))
    return [float(d[k]) for k in PARAMS]


def _mv(theta: torch.Tensor) -> torch.Tensor:
    """World angle -> move action 1..8 (same mapping as train.teacher_actions)."""
    return torch.round(torch.remainder(theta, 2 * np.pi) / (np.pi / 4)).long() % 8 + 1


def aim_bin(ang: torch.Tensor, enemy_ang: torch.Tensor, n_aim: int, offsets_deg=None) -> torch.Tensor:
    """Aim action for a world direction `ang`. Absolute aim: the nearest of n_aim even directions. Relative aim
    (offsets_deg from the env spec, see sim Aim.ts): the offset from the nearest enemy's direction closest to it."""
    if offsets_deg is None:
        return torch.round(torch.remainder(ang, 2 * np.pi) / (2 * np.pi) * n_aim).long() % n_aim
    off = torch.tensor(offsets_deg, dtype=ang.dtype, device=ang.device) * (np.pi / 180)
    rel = torch.remainder(ang - enemy_ang + np.pi, 2 * np.pi) - np.pi
    gap = torch.remainder(rel[:, None] - off[None, :] + np.pi, 2 * np.pi) - np.pi
    return gap.abs().argmin(1)


def script_actions(obs: torch.Tensor, P: torch.Tensor, step_idx: torch.Tensor, slot_idx: torch.Tensor,
                   layout: dict, n_aim: int, offsets_deg=None) -> torch.Tensor:
    """[move, aim, fire] per state. obs [N, D]; P [N, len(PARAMS)] strategy per state; step/slot idx [N] (strafe phase)."""
    S = layout["self"]
    KT, TD = layout["tanks"]
    KP, PD = layout["proj"]
    r, band, strafe, period, dodge, tmax, mmax, lead, firemax = P.unbind(1)
    seen = obs[:, S] > 0.5
    dx, dy = obs[:, S + 1] * POS, obs[:, S + 2] * POS
    d = torch.sqrt(dx * dx + dy * dy).clamp(min=1.0)
    ux, uy = dx / d, dy / d

    # aim: straight at it, or at its position when a bullet would arrive. Bullets don't inherit our velocity
    # (Bullet.ts: fixed launch speed along the barrel), so lead with the enemy's own velocity, not the relative one.
    rvx, rvy = obs[:, S + 6] * VEL, obs[:, S + 7] * VEL
    tx, ty = dx.clone(), dy.clone()
    for _ in range(3):
        t = torch.sqrt(tx * tx + ty * ty) / BULLET_SPEED
        tx, ty = dx + rvx * t * lead, dy + rvy * t * lead
    ang = torch.atan2(ty, tx)
    aim = aim_bin(ang, torch.atan2(dy, dx), n_aim, offsets_deg)

    # movement: hold range r, circle sideways
    radial = torch.where(d > r + band, 1.0, torch.where(d < r - band, -1.0, 0.0))
    radial = torch.where(r <= 0, torch.ones_like(radial), radial)
    side = torch.where(((step_idx // period.clamp(min=1).long()) + slot_idx) % 2 == 0, 1.0, -1.0) * strafe
    mx = ux * radial - uy * side * 0.8
    my = uy * radial + ux * side * 0.8

    # dodge: the most urgent shot (bullet or drone) that will pass within mmax of our hull within tmax ticks
    p0 = S + KT * TD
    pr = obs[:, p0:p0 + KP * PD].reshape(-1, KP, PD)
    live = (pr[:, :, 0] > 0.5) & ((pr[:, :, 11] > 0.5) | (pr[:, :, 12] > 0.5))
    tca = pr[:, :, 15] * 75
    miss = pr[:, :, 16] * POS
    threat = live & (tca > 0) & (tca < tmax[:, None]) & (miss < mmax[:, None])
    tsel = torch.where(threat, tca, torch.full_like(tca, 1e9))
    k = tsel.argmin(1)
    has = threat.any(1) & (dodge > 0.5)
    g = pr[torch.arange(len(k), device=obs.device), k]
    cx = g[:, 1] * POS + g[:, 4] * VEL * g[:, 15] * 75
    cy = g[:, 2] * POS + g[:, 5] * VEL * g[:, 15] * 75
    cn = torch.sqrt(cx * cx + cy * cy)
    pvx, pvy = g[:, 4], g[:, 5]                                  # dead centre: step perpendicular to its path
    ax = torch.where(cn > 1e-3, -cx / cn.clamp(min=1e-3), -pvy)
    ay = torch.where(cn > 1e-3, -cy / cn.clamp(min=1e-3), pvx)
    mx = torch.where(has, ax, mx)
    my = torch.where(has, ay, my)

    # walls: push off when within 300 units (obs: distance to left/right/top/bottom / 2000, clipped)
    near = 0.15
    mx = mx + (obs[:, 8] < near).float() - (obs[:, 9] < near).float()
    my = my + (obs[:, 10] < near).float() - (obs[:, 11] < near).float()

    # nothing on screen: head for the middle of the arena (self obs 6/7 = position / half-size)
    cxm, cym = -obs[:, 6], -obs[:, 7]
    mx = torch.where(seen, mx, cxm)
    my = torch.where(seen, my, cym)

    still = (mx * mx + my * my) < 1e-4
    move = torch.where(still, torch.zeros_like(aim), _mv(torch.atan2(my, mx)))
    fire = (seen & (d < firemax)).long()
    return torch.stack([move, aim, fire], 1)


# --------------------------------------------------------------------------------------------------------- tester

def match_cfg(tanks: list[int], fast: float, games: int) -> dict:
    """Scoreboard conditions: full-strength bots, no randomization, fixed 80 ms latency, normal starts."""
    from .configs import DUEL
    cfg = copy.deepcopy(DUEL)
    cfg.update(slots_per_game=2, learner_slots=1, num_games=games, p_scripted=1.0, bot_skill=[1.0, 1.0],
               dr_scale=0.0, latency_ticks=[2, 2], obs_noise=0, obs_drop=0, class_dropout=0.0,
               close_start=None, fast_build_frac=fast, handicap_by_tank={}, opponent_weights=None,
               opponent_tanks=list(tanks))
    return cfg


def play(act_fn, tanks: list[int], fast: float, per_class: int, workers: int, games: int, seed: int, cfg=None):
    """Play until each class has per_class games. act_fn(obs [n, D] tensor, step) -> actions [n, 3]. -> {tank: outcomes}"""
    from .vecenv import DiepVecEnv
    env = DiepVecEnv(workers, cfg or match_cfg(tanks, fast, games), seed=seed)
    obs, _ = env.reset()
    L = np.nonzero(env.is_learner)[0]
    out: dict[int, list[float]] = defaultdict(list)
    remaining, step = set(tanks), 0
    # Unbiased stopping: once every class has per_class games, keep playing until every game already in progress
    # has finished, and count those too. Stopping at the per_class-th finish instead would drop the long games
    # still running, so the result would depend on how many games run at once.
    draining = None          # learner slots whose current game started before the cutoff (counted when it ends)
    while draining is None or draining:
        act = np.zeros((env.num_slots, 3), np.int32)
        act[L] = act_fn(torch.from_numpy(obs[L]), step, env).cpu().numpy()
        obs, _, info, done, _ = env.step(act)
        step += 1
        for i in L[done[L] == 1]:
            if draining is not None:
                if i not in draining:
                    continue     # a game that started after the cutoff
                draining.discard(i)
            t = int(info[i, 4])
            out[t].append(float(info[i, 0]))
            if t in remaining and len(out[t]) >= per_class:
                remaining.discard(t)
                if remaining:
                    env.set_config({"opponent_tanks": sorted(remaining)})
        if draining is None and not remaining:
            draining = set(int(i) for i in L) - set(int(i) for i in L[done[L] == 1])
    env.close()
    return out


def script_fn(name_or_dict):
    vec = torch.tensor(strategy_vector(name_or_dict))
    def f(obs, step, env):
        n = obs.shape[0]
        a = script_actions(obs, vec.expand(n, -1), torch.full((n,), step), torch.arange(n),
                           env.spec["layout"], env.n_aim, env.spec.get("aim_offsets_deg"))
        a[:, 2] *= getattr(env, "n_fire", 2) - 1                 # fire = every trigger (both Dual Barrel cannons)
        return a
    return f


def main():
    from .evaluate import TANK_NAMES, load
    p = argparse.ArgumentParser()
    p.add_argument("--opponent", nargs="+", required=True)
    p.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    p.add_argument("--fast", type=float, default=0.0, help="share of bots on the fast build (0 = slow builds only)")
    p.add_argument("--per-class", type=int, default=60)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--games", type=int, default=4, help="games per worker (any number: games in progress at the "
                                                             "end are played out and counted, so no bias to short games)")
    p.add_argument("--baseline", default=None, help="also play this checkpoint (most likely action) for comparison")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="append results as JSON lines here")
    a = p.parse_args()
    by_name = {n.lower().replace(" ", ""): t for t, n in TANK_NAMES.items()}
    tanks = [by_name[n.lower().replace(" ", "")] for n in a.opponent]

    entries = [(s, script_fn(s)) for s in a.strategies]
    if a.baseline:
        model, _ = load(a.baseline, torch.device("cpu"))
        def agent(obs, step, env):
            with torch.no_grad():
                return model.act(obs, deterministic=True, with_value=False)[0]
        entries.insert(0, ("AGENT", agent))

    table = {}
    for name, fn in entries:
        t0 = time.time()
        res = play(fn, tanks, a.fast, a.per_class, a.workers, a.games, a.seed)
        table[name] = {t: (float(np.mean(np.array(res[t]) > 0)), float(np.mean(np.array(res[t]) < 0))) for t in tanks}
        row = "  ".join(f"{TANK_NAMES[t][:11]:>11} {w:4.0%}/{l:4.0%}" for t, (w, l) in table[name].items())
        print(f"{name:>16}  {row}   ({time.time() - t0:.0f}s)", flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps({"strategy": name, "params": None if name == "AGENT" else
                                    dict(zip(PARAMS, strategy_vector(name))), "fast": a.fast,
                                    "per_class": a.per_class,
                                    "result": {TANK_NAMES[t]: v for t, v in table[name].items()}}) + "\n")
    print("\nbest script per class (win / loss):")
    for t in tanks:
        best = max((n for n in table if n != "AGENT"), key=lambda n: table[n][t][0] - 0.5 * table[n][t][1])
        base = f"   agent {table['AGENT'][t][0]:.0%}/{table['AGENT'][t][1]:.0%}" if "AGENT" in table else ""
        print(f"  {TANK_NAMES[t]:>12}: {best} {table[best][t][0]:.0%}/{table[best][t][1]:.0%}{base}")


if __name__ == "__main__":
    main()
