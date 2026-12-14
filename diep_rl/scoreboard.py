"""Scoreboard: how a checkpoint does against every opponent class, under match conditions.

Every class at full strength, its most likely action every step (as in the real match), normal starts, no
randomization. Gun/sniper/trap/drone classes are played with both bot builds (their usual slow one and the fast
0/0/0/5/7/7/7/7 one) and their score is the average of the two. Penta Shot (held out of training) is reported
on its own line and not counted in the average.

    python -m diep_rl.scoreboard runs/fix3/ckpt_002650.pt runs/close1/latest.pt --per-class 40 --workers 4

Results are printed side by side and appended to scoreboard.jsonl next to each checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .configs import DUEL, HOLDOUT_TANKS
from .evaluate import TANK_NAMES, load
from .vecenv import DiepVecEnv

RAM_AND_THRUSTER = set(DUEL.get("ram_tank_ids") or [23, 24, 38, 50, 51])


def play(model, ck, dev, tanks: list[int], fast: float, per_class: int, workers: int, games: int, seed: int):
    """Play until every class in `tanks` has at least per_class finished games. Returns {tank: [outcomes]}."""
    cfg = copy.deepcopy(ck.get("env", DUEL))
    cfg.pop("external", None)  # a run trained with --rival: no rival games unless asked for
    cfg.pop("bot_skill_by_tank", None)
    cfg.update(mode="duel", slots_per_game=2, learner_slots=1, num_games=games, p_scripted=1.0, bot_skill=[1.0, 1.0],
               dr_scale=0.0, latency_ticks=[2, 2], obs_noise=0, obs_drop=0, class_dropout=0.0,
               mask_class_ids=HOLDOUT_TANKS, close_start=None, fast_build_frac=fast, handicap_by_tank={},
               opponent_weights=None, opponent_tanks=list(tanks))
    env = DiepVecEnv(workers, cfg, seed=seed)
    obs, _ = env.reset()
    L = np.nonzero(env.is_learner)[0]
    by_tank: dict[int, list[float]] = defaultdict(list)
    remaining = set(tanks)
    while remaining:
        with torch.no_grad():
            act = np.zeros((env.num_slots, 3), np.int32)
            act[L] = model.act(torch.from_numpy(obs).to(dev)[L], deterministic=True, with_value=False)[0].cpu().numpy()
        obs, _, info, done, _ = env.step(act)
        for i in L[done[L] == 1]:
            t = int(info[i, 4])
            by_tank[t].append(float(info[i, 0]))
            if t in remaining and len(by_tank[t]) >= per_class:
                remaining.discard(t)
                if remaining:
                    env.set_config({"opponent_tanks": sorted(remaining)})
    env.close()
    return by_tank


def wld(outcomes: list[float]) -> tuple[float, float, float]:
    r = np.array(outcomes)
    return float(np.mean(r > 0)), float(np.mean(r < 0)), float(np.mean(r == 0))


def score(path: str, a, dev) -> dict:
    model, ck = load(path, dev)
    train_tanks = [t for t in DUEL["opponent_tanks"] if t not in HOLDOUT_TANKS]
    all_tanks = train_tanks + list(HOLDOUT_TANKS)
    shooters = [t for t in all_tanks if t not in RAM_AND_THRUSTER]
    t0 = time.time()
    print(f"{path}: slow builds, {len(all_tanks)} classes x {a.per_class} games...", flush=True)
    slow = play(model, ck, dev, all_tanks, 0.0, a.per_class, a.workers, a.games, a.seed)
    print(f"{path}: fast builds, {len(shooters)} classes x {a.per_class} games...", flush=True)
    fast = play(model, ck, dev, shooters, 1.0, a.per_class, a.workers, a.games, a.seed + 1)
    rows = {}
    for t in all_tanks:
        s = wld(slow[t])
        f = wld(fast[t]) if t in fast else None
        both = [s] + ([f] if f else [])
        rows[t] = dict(name=TANK_NAMES.get(t, str(t)), slow=s, fast=f, n_slow=len(slow[t]), n_fast=len(fast.get(t, [])),
                       win=float(np.mean([x[0] for x in both])), loss=float(np.mean([x[1] for x in both])))
    train = [rows[t] for t in train_tanks]
    res = dict(ckpt=str(path), update=ck.get("update"), steps=ck.get("global_step"), per_class=a.per_class,
               mean_win=float(np.mean([r["win"] for r in train])), mean_loss=float(np.mean([r["loss"] for r in train])),
               worst5=[(r["name"], round(r["win"], 3)) for r in sorted(train, key=lambda r: r["win"])[:5]],
               penta=rows[HOLDOUT_TANKS[0]] if HOLDOUT_TANKS else None,
               classes={str(t): r for t, r in rows.items()}, minutes=round((time.time() - t0) / 60, 1))
    with open(Path(path).parent / "scoreboard.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--per-class", type=int, default=40, help="games per class per build")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--games", type=int, default=16, help="games per worker")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    results = [score(c, a, dev) for c in a.ckpts]

    names = [Path(r["ckpt"]).parent.name + "/" + Path(r["ckpt"]).stem.replace("ckpt_00", "") for r in results]
    pct = lambda x: f"{x:4.0%}"
    print()
    print("win/loss vs each class at full strength (slow build | fast build), sorted by the first checkpoint's win rate")
    print(f"{'class':15s}" + "".join(f"  {n[:26]:>26s}" for n in names))
    first = results[0]["classes"]
    for t in sorted(first, key=lambda k: first[k]["win"]):
        cells = []
        for r in results:
            c = r["classes"][t]
            sl = f"{pct(c['slow'][0])}/{pct(c['slow'][1])}"
            fa = f"{pct(c['fast'][0])}/{pct(c['fast'][1])}" if c["fast"] else "    -    "
            cells.append(f"{sl} | {fa}")
        held = " (held out)" if int(t) in HOLDOUT_TANKS else ""
        print(f"{(first[t]['name'] + held)[:15]:15s}" + "".join(f"  {c:>26s}" for c in cells))
    print()
    for n, r in zip(names, results):
        pe = r["penta"]
        print(f"{n}: mean over training classes win {r['mean_win']:.1%} loss {r['mean_loss']:.1%} | "
              f"Penta slow {pe['slow'][0]:.0%}/{pe['slow'][1]:.0%} fast {pe['fast'][0]:.0%}/{pe['fast'][1]:.0%} | "
              f"worst: {', '.join(f'{k} {v:.0%}' for k, v in r['worst5'])} | {r['minutes']} min")


if __name__ == "__main__":
    main()
