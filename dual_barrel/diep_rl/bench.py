"""Measure raw simulator throughput (random actions, no Python in the loop).

    python -m diep_rl.bench --workers 20 --preset duel
"""

import argparse
import copy
import json

from .configs import PRESETS
from .vecenv import DiepVecEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preset", default="duel", choices=list(PRESETS))
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--pin-cpus", action="store_true")
    a = p.parse_args()
    cfg = copy.deepcopy(PRESETS[a.preset])
    if a.games:
        cfg["num_games"] = a.games
    env = DiepVecEnv(a.workers, cfg, pin_cpus=a.pin_cpus)
    res = env.benchmark(a.steps)
    env.close()
    slot_sps = sum(r["slot_steps_per_sec"] for r in res)
    learner_frac = env.learner_slots / env.slots_per_game
    print(json.dumps(res[0]))
    print(f"total: {slot_sps:,.0f} slot-steps/s, ~{slot_sps * learner_frac:,.0f} learner steps/s, "
          f"{sum(r['ticks_per_sec'] for r in res):,.0f} game ticks/s across {a.workers} workers")


if __name__ == "__main__":
    main()
