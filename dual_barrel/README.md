# danny/dual_barrel/ — Dual Barrel agent

PPO self-play agent that plays diep.io's **Dual Barrel** in 1v1 against the 32 scripted bot classes and past copies
of itself. Same trainer, sim and tools as [the Booster](../booster/README.md) (this folder started as a copy of it),
with the tank, two triggers and a shotgun-range reward added. Not trained yet.

## The tank

diepcustom has no Shotgun or Dual Barrel, so `sim/tools/add_shotgun_tanks.py` adds both to
`sim/src/Const/TankDefinitions.json`: **Machine Gun → Shotgun (level 30) → Dual Barrel (level 45)**. Each Dual Barrel
cannon fires 12 pellets (3 groups of 4); **left click fires the left cannon, right click the right one**.

| | Value | Source |
|---|---|---|
| Pellet damage | 3.15 + 1.35 per point (0.45 per bullet) | diep.io wiki (its per-point 1.5 looks copied from Shotgun) |
| Pellet penetration | 1.2 + 0.9 per point | wiki |
| Reload | 90 ticks, 48 at 7 points | wiki; the clip's ~50 agrees |
| Pellet speed | 1.1× / 1.0× / 0.9× per group, ~41 units/tick at 7 bullet speed | wiki; clip agrees |
| Pellet size | 0.31 of the tank's radius | in-game screenshot and clip |
| Spread | ±11° | in-game screenshot |
| Recoil | 0.58 per pellet: ~14 units/tick backwards per volley | clip (alternate cannons, no keys held) |
| Lifetime | 35 ticks (~2,000 units at max bullet speed, the agent's build) | clip: every volley fades 84–87 frames after firing |
| Looks | narrow twin barrels under a wide drawn-only barrel | wiki pictures |

Clip measurements are rough (about ±15%) and assume a level-45 player. Shotgun's recoil and lifetime are copied from
Dual Barrel's. To change a number, edit the table at the top of the generator and rerun it (then rebuild):

```bash
python sim/tools/add_shotgun_tanks.py && (cd sim && npx tsup)
```

## What differs from the Booster

- **4 fire choices** (`n_fire=4`): off / left / right / both. The env sends them as left and right mouse buttons
  (`Player.applyInputs`); a barrel's `trigger` field (`"left"`, `"right"`, `"none"` for drawn-only) picks its button
  (`Barrel.ts`). The policy's fire head has 4 outputs, so **Booster checkpoints can't be loaded with `--init`**.
- **Presets** (`diep_rl/configs.py`): `duel` and `ffa` play the Dual Barrel, build `0/0/0/7/7/7/7/5`
  (regen / max HP / body / bullet speed / pen / damage / reload / move). The duel reward has no pull toward a preferred
  distance (`approach` is 0), but costs 0.02 per second for every 1,000 units it stays beyond 1,200 (`range_cost`,
  `range_far`; not against rammers, which come to it anyway), and drops the Booster's thrust bonus (`aim_boost`).
  Getting hit costs 1.5 per health bar, as much as hitting pays (`damage_taken`; the Booster's was 1.0), and each
  dodged bullet pays 0.02, up to 0.5 a game (`dodge`): a bullet that was on course to hit it and went past.
  Against rammers it pays 0.02 per second for every 100 units it is closer than 800 (`ram_near_cost`).
- **Close starts**: 40% of training games start 300–700 apart, except against rammers, where they start 900–1,200
  apart and never closer than 900 (`close_start_ram`), so it gets a few volleys before contact.
- **Aim** (`aim_relative`, `sim/src/Headless/Aim.ts`): the 24 aim actions are offsets from the nearest enemy tank on
  screen (0, ±3, ±6, ±10, ±15, ±21, ±28, ±38, ±50, ±70, ±100, ±140, 180 degrees), not 24 fixed compass directions.
  "Aim at it" is always the same action, small offsets lead a moving target, large ones still reach drones,
  rockets or a backwards shot for recoil. With no enemy on screen the offset turns from its last aim. Checkpoints
  from before this used absolute aim: start from one with `--init ... --reset-aim`.
- **Opponents**: 80% scripted bots, 20% past copies of itself (`p_scripted=0.8`).
- **Bot playstyles** (`sim/src/Headless/Bots.ts`): every shooter bot is aggressive (about half its usual distance,
  less strafing), balanced, or passive (1.5x the distance up to 1,050, backs off below half health but stays in
  view), a third each. Half of full-strength drone bots hide behind their own drones and minions instead of
  strafing. Every bot that loses sight of its target keeps chasing it, and shooting at where it last saw it, for
  3 s. All of this applies in the scoreboard too, so its scores aren't comparable with runs scored before it.
- **Dashboard by build**: each finished game against a bot also reports the bot's build (info column 26: 1 slow,
  2 fast, 0 for rammers). The dashboard charts win rate vs slow and fast builds, and each class bar shows
  "overall · slow / fast".
- New tanks get ids 56 and 57. The observation's one-hot covers ids 0–55, so its own class shows only as "unknown".
- **Cannon inputs** (`sim/src/Headless/Observation.ts`): the self part of the observation ends with which trigger
  was held last step (left, right) and each trigger's reload progress (0 just after a shot, 1 loaded). So the agent
  knows which cannon is ready. The observation is 3 numbers longer than the Booster's, which is another reason
  Booster checkpoints don't load here.
- **Projectiles that shoot**: each enemy projectile has a flag (the projectile slot that used to be unused) set for
  ones that fire bullets of their own: Skimmer missiles, Rocketeer rockets, Factory minions. They also count as half as
  far away when picking the 32 nearest projectiles, so a missile's own spray can't crowd it out of view.

## Setup

```bash
cd danny/dual_barrel/sim && npm install && npx tsup   # builds sim/lib/Headless/main.js
cd ..                                                # run everything below from danny/dual_barrel/
```

`python -m diep_rl...` from this folder uses this folder's `diep_rl`. Don't `pip install -e` both projects into one
environment: they share the package name `diep_rl`.

## Train

```bash
# smoke test (minutes), then watch it: both cannons fire, 12 pellets a volley, the tank kicked back when it fires
python -m diep_rl.train --workers 4 --run dualtest --total-steps 2e5 --save-every 10
python -m diep_rl.record runs/dualtest/latest.pt --episodes 2

# full run
python -m diep_rl.train --workers 20 --pin-cpus --device cuda:0 --run dual1
python -m diep_rl.validate runs/dual1 --watch      # second GPU
python dashboard/server.py                         # http://127.0.0.1:8765
```

Everything else (`--class-share`, `--fast-by-tank`, `--script-teach`, `--lr-final`, `--ema`, `--rival`) works as in
[the Booster's README](../booster/README.md).

## Evaluate

```bash
python -m diep_rl.scoreboard runs/dual1/ema_latest.pt --per-class 100   # vs all 32 classes, slow and fast builds
python -m diep_rl.scripts --opponent Triplet Annihilator --per-class 100 # scripted strategies, as Dual Barrel
```

The wiki expects a shotgun to beat Destroyer-type tanks (Hybrid, Annihilator) and rammers, and to struggle against
long-range classes, trappers and drone swarms.

## Live

```bash
cd sim && CHEATS=1 npm run serve
```

In the browser, `game_set_tank Dual Barrel` (exact name) switches tank. The new tanks aren't in the client's upgrade
tree (`upgradesFrom` is read by the headless sim only), and whether the archived client draws ids 56/57 is untested.
`diep_rl.play` sends the 4-way fire to the live server too.
