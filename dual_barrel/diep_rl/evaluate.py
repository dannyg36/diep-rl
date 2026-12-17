"""Evaluate a checkpoint in 1v1s.

    python -m diep_rl.evaluate runs/duel1/latest.pt --episodes 400            # vs scripted bots, per class
    python -m diep_rl.evaluate runs/duel1/latest.pt --vs runs/duel1/ckpt_000500.pt   # head to head
"""

from __future__ import annotations

import argparse
import copy
from collections import defaultdict

import numpy as np
import torch

from .configs import DUEL, HOLDOUT_TANKS
from .model import Policy, upgrade_checkpoint
from .vecenv import DiepVecEnv

TANK_NAMES = {0: "Tank", 2: "Triplet", 5: "Octo Tank", 10: "Destroyer", 12: "Overlord", 14: "Penta Shot",
              17: "Necromancer", 18: "Triple Twin", 20: "Gunner", 21: "Stalker", 22: "Ranger", 23: "Booster",
              24: "Fighter", 25: "Hybrid", 26: "Manager", 28: "Predator", 29: "Sprayer", 32: "Gunner Trapper",
              33: "Overtrapper", 34: "Mega Trapper", 35: "Tri-Trapper", 38: "Landmine", 39: "Auto Gunner",
              40: "Auto 5", 42: "Spread Shot", 43: "Streamliner", 48: "Battleship", 49: "Annihilator",
              50: "Auto Smasher", 51: "Spike", 52: "Factory", 54: "Skimmer", 55: "Rocketeer", 56: "Shotgun", 57: "Dual Barrel", 100: "Rival"}


def rival_patch(model: str) -> tuple[dict, str]:
    """Env settings to fight the rival Penta bot (JavaScript, in the repo's rikhil/ folder) instead of our bots.
    It plays a level-45 Penta Shot with his build 7/7/7/7/5/0/0/0 in server order (0/0/0/5/7/7/7/7 in our display
    order) and sees the same screen frame it gets in its own simulator. model: a name from rikhil/models or a .json."""
    import json
    from pathlib import Path
    import os
    # Rikhil's code isn't in this repo: point RIKHIL_DIR at the rikhil/ folder of a clone of r1khilt/diep-rl
    root = Path(os.environ.get("RIKHIL_DIR", Path(__file__).resolve().parents[2] / "rikhil"))
    mp = Path(model) if model.endswith(".json") else root / "models" / f"{model.lower()}.json"
    if not mp.exists():
        raise SystemExit(f"no model {mp}; set RIKHIL_DIR to the rikhil/ folder of a clone of r1khilt/diep-rl")
    name = mp.stem.capitalize()
    return dict(p_scripted=1.0, opponent_tanks=[14], handicap_by_tank={}, opponent_weights=None, external=dict(
        module=str(root / "season4" / "agents.js"), weights=json.loads(mp.read_text()),
        tank=14, build="0/0/0/5/7/7/7/7", name=f"{name} (rival)")), name


def load(path, dev):
    ck = upgrade_checkpoint(torch.load(path, map_location=dev))
    m = Policy(ck["layout"], ck["n_move"], ck["n_aim"], hidden=ck["hidden"], legacy_pool=not ck.get("pool_fix"),
               n_fire=ck.get("n_fire", 2)).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), ck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--vs", default=None, help="second checkpoint for a head-to-head")
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--games", type=int, default=16)
    p.add_argument("--randomize", action="store_true", help="keep physics/latency/noise randomization on")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--skill", type=float, default=1.0, help="bot skill 0..1 (1 = full strength)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--opponent", nargs="*", default=None,
                   help='bot classes to play, by name, e.g. --opponent "Penta Shot" Triplet (default: the training classes)')
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--rival", nargs="?", const="tempo", default=None, metavar="MODEL",
                   help="fight the rival Penta bot: a model name from the repo's rikhil/models (default tempo) or a .json")
    p.add_argument("--fast", type=float, default=0.0,
                   help="share of gun/drone bots with the fast 0/0/0/5/7/7/7/7 build (0 = usual slow builds, 1 = all fast)")
    p.add_argument("--seconds", type=float, default=None,
                   help="game length before a timeout draw (default: the run's, 90 s). The real match has no timer.")
    a = p.parse_args()
    dev = torch.device(a.device)

    me, ck = load(a.ckpt, dev)
    cfg = copy.deepcopy(ck.get("env", DUEL))
    cfg.pop("external", None)  # a run trained with --rival: no rival games unless asked for
    cfg.update(mode="duel", slots_per_game=2, learner_slots=1, num_games=a.games,
               p_scripted=0.0 if a.vs else 1.0, bot_skill=[a.skill, a.skill])
    if not a.randomize:
        cfg.update(dr_scale=0.0, latency_ticks=[2, 2], obs_noise=0, obs_drop=0)
    cfg.update(class_dropout=0.0, close_start=None, fast_build_frac=a.fast)
    if a.opponent:
        by_name = {n.lower().replace(" ", ""): t for t, n in TANK_NAMES.items()}
        bad = [n for n in a.opponent if n.lower().replace(" ", "") not in by_name]
        if bad:
            raise SystemExit(f"unknown tank {bad}; e.g. {', '.join(sorted(TANK_NAMES.values())[:8])} ...")
        cfg.update(opponent_tanks=[by_name[n.lower().replace(" ", "")] for n in a.opponent])
    if a.rival:
        cfg.update(rival_patch(a.rival)[0])
    if a.seconds:
        cfg["max_game_ticks"] = int(a.seconds * 25)
    opp = load(a.vs, dev)[0] if a.vs else None

    env = DiepVecEnv(a.workers, cfg, seed=a.seed)
    obs, ctrl = env.reset()
    L = np.nonzero(env.is_learner)[0]
    results, by_tank = [], defaultdict(list)
    dealt, taken = [], []   # per game: HP of damage the agent dealt to / took from the enemy tank (bullet + ram)
    shots = np.zeros(10)   # front-gun shots by distance band: [fired, hit] x 5 (needs the shot counter in the sim)
    while len(results) < a.episodes:
        x = torch.from_numpy(obs).to(dev)
        act = np.zeros((env.num_slots, 3), np.int32)
        with torch.no_grad():
            act[L] = me.act(x[L], deterministic=a.deterministic, with_value=False)[0].cpu().numpy()
            if opp is not None:
                act[L + 1] = opp.act(x[L + 1], deterministic=a.deterministic, with_value=False)[0].cpu().numpy()
        obs, rew, info, done, ctrl = env.step(act)
        for i in L[done[L] == 1]:
            results.append(info[i, 0])
            if info.shape[1] >= 13:
                dealt.append(info[i, 11] + info[i, 8]); taken.append(info[i, 12] + info[i, 9])
            if info.shape[1] >= 24:
                shots += info[i, 14:24]
            by_tank[int(info[i, 4])].append(info[i, 0])
    env.close()

    r = np.array(results)
    print(f"{len(r)} episodes: win {np.mean(r > 0):.1%}  loss {np.mean(r < 0):.1%}  draw {np.mean(r == 0):.1%}")
    if dealt:
        print(f"damage per game: dealt {np.mean(dealt):.0f} HP, taken {np.mean(taken):.0f} HP; "
              f"games where it landed any damage: {np.mean(np.array(dealt) > 0):.0%}")
    if shots.sum() > 0:
        bands = ["under 500", "500-700", "700-900", "900-1200", "over 1200"]
        fired = shots[0::2]
        print("front-gun shots by distance when fired: hit rate (hits / shots, share of all shots)")
        for k, b in enumerate(bands):
            print(f"  {b:>10}: {shots[2*k+1] / max(fired[k], 1):5.1%}  ({int(shots[2*k+1])} / {int(fired[k])}, {fired[k] / fired.sum():.0%} of shots)")
        print(f"  {'overall':>10}: {shots[1::2].sum() / fired.sum():5.1%}")
    if not a.vs:
        print("\nper opponent class (win / loss / n):")
        for t, v in sorted(by_tank.items(), key=lambda kv: -np.mean(np.array(kv[1]) > 0)):
            v = np.array(v)
            print(f"  {TANK_NAMES.get(t, t):>14}: {np.mean(v > 0):5.0%} / {np.mean(v < 0):5.0%} / {len(v)}")


if __name__ == "__main__":
    main()
