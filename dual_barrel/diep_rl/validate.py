"""Held-out validation: score checkpoints against opponent classes the agent never trains on (Penta Shot).

    python -m diep_rl.validate runs/duel1 --watch          # score every new checkpoint as training saves it
    python -m diep_rl.validate runs/duel1                  # score the checkpoints that exist now, then exit

Writes runs/<run>/val.jsonl (one line per checkpoint), which the dashboard plots.
Runs on a second GPU when there is one (cuda:1), so it doesn't slow training.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from .configs import HOLDOUT_TANKS, PENTA_SHOT

VAL_TANKS = HOLDOUT_TANKS or [PENTA_SHOT]  # no held-out class any more: keep tracking Penta
from .evaluate import load
from .vecenv import DiepVecEnv


def score(ckpt: Path, episodes: int, workers: int, games: int, dev, seed: int, skill: float = 1.0) -> dict:
    model, ck = load(ckpt, dev)
    cfg = copy.deepcopy(ck["env"])
    cfg.pop("external", None)  # a run trained with --rival: no rival games unless asked for
    trained_on = set(cfg.get("opponent_tanks", []))
    leaked = sorted(trained_on & set(HOLDOUT_TANKS))
    # match conditions: 1v1 at 45, scripted held-out opponent, no randomization
    cfg.update(mode="duel", slots_per_game=2, learner_slots=1, num_games=games, p_scripted=1.0,
               opponent_tanks=VAL_TANKS, dr_scale=0.0, latency_ticks=[1, 2], obs_noise=0, obs_drop=0,
               class_dropout=0.0, close_start=None, fast_build_frac=0.0,
               start_level=[45, 45], opponent_start_level=[45, 45], bot_skill=[skill, skill])
    cfg.pop("bot_skill_by_tank", None)
    env = DiepVecEnv(workers, cfg, seed=seed)  # fixed seed: every checkpoint faces the same games
    obs, _ = env.reset()
    L = np.nonzero(env.is_learner)[0]
    outcomes, lengths = [], []
    while len(outcomes) < episodes:
        with torch.no_grad():
            act = np.zeros((env.num_slots, 3), np.int32)
            act[L] = model.act(torch.from_numpy(obs).to(dev)[L], deterministic=True, with_value=False)[0].cpu().numpy()
        obs, _, info, done, _ = env.step(act)
        for i in L[done[L] == 1]:
            outcomes.append(info[i, 0])
            lengths.append(info[i, 5] / 25)
    env.close()
    r = np.array(outcomes[:episodes])
    return {"update": ck.get("update"), "steps": ck.get("global_step"), "ckpt": ckpt.name,
            "val_win": round(float(np.mean(r > 0)), 3), "val_loss": round(float(np.mean(r < 0)), 3),
            "val_draw": round(float(np.mean(r == 0)), 3), "val_len_s": round(float(np.mean(lengths)), 1),
            "n": int(len(r)), "holdout": HOLDOUT_TANKS, "leaked": leaked, "time": round(time.time(), 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--games", type=int, default=16)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--easy-skill", type=float, default=0.5, help="also score vs held-out bots at this skill (progress before full strength)")
    p.add_argument("--device", default="cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))
    a = p.parse_args()
    run, dev = Path(a.run), torch.device(a.device)
    out = run / "val.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l).get("ckpt") for l in out.read_text().splitlines() if l.strip()}
    print(f"validating {run} on {dev}; {len(done)} checkpoint(s) already scored", flush=True)
    waiting_since = None
    while True:
        todo = [c for c in sorted(run.glob("ckpt_*.pt")) if c.name not in done]
        if not todo and a.watch:
            if waiting_since is None:
                waiting_since = time.time()
                print("waiting for the next checkpoint (training saves one every --save-every updates)...", flush=True)
        for c in todo:
            waiting_since = None
            print(f"scoring {c.name} ({a.episodes} games vs {VAL_TANKS})...", flush=True)
            try:
                res = score(c, a.episodes, a.workers, a.games, dev, a.seed)
                if a.easy_skill < 1.0:
                    easy = score(c, a.episodes // 2, a.workers, a.games, dev, a.seed, skill=a.easy_skill)
                    res.update(val_win_easy=easy["val_win"], val_loss_easy=easy["val_loss"], easy_skill=a.easy_skill)
            except (EOFError, RuntimeError) as e:  # checkpoint still being written
                print(f"skip {c.name} for now: {e}")
                continue
            if res["leaked"]:
                print(f"WARNING: {c.name} trained against held-out classes {res['leaked']}: not a clean validation")
            print(json.dumps(res), flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            done.add(c.name)
        if not a.watch:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
