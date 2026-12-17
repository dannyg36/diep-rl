# danny/booster/ — Booster agent

PPO self-play agent for a diep.io-style game, trained on a headless copy of
[diepcustom](https://github.com/abcxff/diepcustom) (vendored in `sim/`, AGPL-3.0).

## Final model

`models/final_latest.pt`: a Booster with build **0/2/3/0/7/7/7/7** (regen / max HP / body damage / bullet speed /
penetration / bullet damage / reload / movement), so a gun Booster that keeps its distance rather than a rammer.

**Overall: 81.1% wins, 14.2% losses, 4.7% timeout draws** against all 32 scripted bot classes at full strength.

| | Win | Loss |
|---|---|---|
| All 32 classes | 81.1% | 14.2% |
| Slow builds (all 32 classes) | 71.3% | 21.0% |
| Fast builds (the 27 gun and drone classes) | 90.3% | 7.6% |
| Penta Shot, slow build | 41% | 23% |
| Penta Shot, fast build | 62% | 16% |

How it's measured (`python -m diep_rl.scoreboard models/final_latest.pt --per-class 100`): 1v1 at level 45, bots at
full strength, no randomization, the policy's most likely action, 100 games per class per build. Each class counts
equally; a gun or drone class's score is the average of its two builds. Bots use their class's standard build
("slow") or the 0/0/0/5/7/7/7/7 fast build. Accurate to about ±1 point overall, ±5–10 per class.

How it was trained: PPO with self-play (40% of games vs past copies, 60% vs scripted bots of all classes), a
per-class difficulty curriculum, and extra games against the classes it loses to. The last two runs (`polish1`, then
`final`, 300M steps in all) lowered the learning rate over the run (1e-4 to 1e-5) so the policy settles; `final`
also put Penta Shot in 40% of bot games (`--class-share 14=0.4`), taking it from 14% to 41% wins (slow build) while
the average over all classes went from 77.6% to 81.1%.

Weakest matchups: Auto Gunner and Factory (slow builds), then Penta Shot and Battleship.

<details><summary>Win / loss against every class</summary>

| Class | Slow build (win / loss) | Fast build (win / loss) |
|---|---|---|
| Auto Gunner | 23% / 58% | 73% / 24% |
| Factory | 34% / 65% | 62% / 38% |
| Penta Shot | 41% / 23% | 62% / 16% |
| Battleship | 35% / 46% | 87% / 7% |
| Overtrapper | 46% / 12% | 81% / 14% |
| Spread Shot | 53% / 22% | 83% / 14% |
| Triplet | 47% / 21% | 98% / 1% |
| Sprayer | 51% / 15% | 97% / 2% |
| Skimmer | 62% / 35% | 87% / 13% |
| Triple Twin | 58% / 42% | 94% / 6% |
| Destroyer | 69% / 31% | 83% / 17% |
| Hybrid | 71% / 28% | 83% / 16% |
| Manager | 66% / 17% | 93% / 1% |
| Predator | 67% / 32% | 98% / 2% |
| Gunner Trapper | 67% / 32% | 98% / 2% |
| Landmine | 83% / 17% | — |
| Streamliner | 69% / 29% | 98% / 1% |
| Gunner | 71% / 27% | 97% / 2% |
| Auto 5 | 75% / 24% | 95% / 4% |
| Overlord | 80% / 13% | 90% / 8% |
| Stalker | 76% / 24% | 98% / 0% |
| Annihilator | 87% / 12% | 92% / 8% |
| Rocketeer | 90% / 10% | 91% / 9% |
| Spike | 91% / 9% | — |
| Ranger | 88% / 11% | 100% / 0% |
| Auto Smasher | 94% / 6% | — |
| Mega Trapper | 95% / 4% | 100% / 0% |
| Tri-Trapper | 95% / 4% | 100% / 0% |
| Octo Tank | 99% / 1% | 99% / 1% |
| Necromancer | 100% / 0% | 98% / 0% |
| Fighter | 99% / 1% | — |
| Booster | 100% / 0% | — |

Rammers and smashers have one build, so no fast column.
</details>

## Setup

```bash
cd danny/booster/sim && npm install && npx tsup   # builds sim/lib/Headless/main.js
cd .. && pip install -e .                    # numpy + torch
python -m diep_rl.bench --workers 20         # measure sim speed first
```

## Train

```bash
# stage 1: 1v1 at level 45 vs scripted bots (32 classes) + past versions of itself
python -m diep_rl.train --preset duel --workers 20 --pin-cpus --run duel1

# stage 2: FFA (8 tanks, shapes, level 1-45, levels up Flank Guard -> Tri-Angle -> Booster)
python -m diep_rl.train --preset ffa --workers 20 --pin-cpus --run ffa1 --init runs/duel1/latest.pt

# override any env setting: --set key=<json>
python -m diep_rl.train --preset duel --set agent_build='"5/7/7/0/0/0/7/7"' --set p_scripted=0.7
```

Logs: `runs/<run>/log.jsonl` (one line per update; `win_bot` / `win_self` = win rate vs scripted bots /
vs self-play snapshots, `win_vs_bot_by_tank` every 10 updates). Checkpoints: `runs/<run>/latest.pt`.

## Dashboard

```bash
python dashboard/server.py            # from danny/booster/ -> http://127.0.0.1:8765, refreshes every 10 s
ssh -L 8765:localhost:8765 <host>     # from your laptop when training runs on a remote box
```

Progress and ETA, win rates (vs bots / vs past self), held-out validation vs Penta Shot, per-class win rates, what the policy is doing
(aim error toward the enemy, fighting distance, firing, idling, game length) and PPO health (entropy, KL, clip
fraction, value loss, speed). Behaviour charts need a run started after they were added to `train.py`.

## Validation

Penta Shot was held out of training for the 1v1; it is now a normal training class (`HOLDOUT_TANKS` in `configs.py`
is empty). `validate` still scores each checkpoint against full-strength Penta Shot, on a second GPU if there is one:

```bash
python -m diep_rl.validate runs/duel1 --watch      # writes runs/duel1/val.jsonl, shown on the dashboard
```

## Evaluate

```bash
python -m diep_rl.evaluate runs/duel1/latest.pt --episodes 400               # per-class win rates vs bots
python -m diep_rl.evaluate runs/duel1/latest.pt --vs runs/duel1/ckpt_000500.pt  # head to head
```

Eval turns randomization off (stock physics, fixed 80 ms latency, no obs noise) unless `--randomize`.

## Live match on a diepcustom server

Needs **Node 20–24** (the websocket library doesn't support newer Node). Training workers run on any Node.

```bash
cd danny/booster/sim && npm run serve        # web client on :8080 (PORT=...), agent port on 127.0.0.1:8091 (AGENT_PORT/AGENT_HOST)
cd danny/booster && python -m diep_rl.play runs/duel1/latest.pt --name danny            # spawns a level-45 Booster in FFA
python -m diep_rl.play runs/duel1/latest.pt --name danny --spawn -1000 0        # fixed spawn (map centre = 0 0)
```

Open http://localhost:8080 to watch (you spawn as a normal player). The agent sees exactly the training
observation with noise off, and acts every 2 ticks.

## What's in the sim

- **Engine** — diepcustom's real tank / bullet / recoil / collision code at 25 ticks/s. Patches (all marked):
  headless stepping (`GameServer.step`), `Physics/Params.ts` multipliers, `bans.ts` import split,
  and a HashGrid fix (it zero-filled a 16.8 MB bitset every tick; 5x faster and now scales across cores).
- **Domain randomization**, per game: friction ±10%, move speed ±10%, recoil ±15%, bullet speed/damage/
  penetration/range ±10%, body damage ±10%, reload ±10%, knockback ±15%, regen ±20% (`dr_scale` scales all).
- **Latency** 0–4 ticks (0–160 ms) per episode, applied to the policy *and* bots.
- **Observation** limited to the 16:9 screen at the tank's real FOV; Gaussian position noise and random
  entity drop-out. Self + 8 nearest enemy tanks (class one-hot) + 32 enemy projectiles (with
  time-to-closest-approach / miss distance) + 16 shapes.
- **Actions**: 9 move directions × 24 aim angles × fire. Policy acts every 2 ticks (12.5 Hz).
- **Opponents**: each episode either a scripted bot (random class from 32, build, aim error, preferred range,
  dodging) or a frozen past snapshot of the agent (pool of 24, 40% current weights).
- **Rewards** — duel: ±1 win/loss + 0.5 × (damage dealt − damage taken) as health fractions.
  FFA: 0.5 × Δlog(score) + 0.5 per tank kill − 0.3 × damage taken − 1 on death.

## Build

Default agent build is **0/2/3/0/7/7/7/7** (regen / max HP / body / bullet speed / pen / damage / reload /
move): Booster with strong thruster bullets. Change `agent_build` / `agent_priority` in `diep_rl/configs.py`.


### Finding the bot in a live game
- Pick **FFA** on the client's start screen (the bot only joins FFA).
- `python -m diep_rl.play <ckpt> --near 600 --respawn` spawns it 600 units from the first browser player, after the arena countdown. It shows on the scoreboard.


### Videos
```bash
pip install pillow imageio-ffmpeg
python -m diep_rl.record runs/duel4/latest.pt --episodes 3                 # vs random full-strength bots
python -m diep_rl.record runs/duel4/latest.pt --opponent Triplet Penta     # specific classes
python -m diep_rl.record runs/duel4/latest.pt --self                       # vs itself
```
MP4s go to `runs/<run>/videos/`. Blue is the agent, red its opponent.

### Playtest against the training bots yourself
```bash
cd sim && CHEATS=1 npm run serve                                     # K = level up for browser players
python -m diep_rl.bots Triplet Octo --skill 0.5 --near 900 --respawn  # in another window
```
Join FFA at http://localhost:8080, hold K to reach 45, upgrade to Booster and spend stats with keys 1-8.
Bots use the same brain, build and skill scale as in training; Ctrl-C removes them.
