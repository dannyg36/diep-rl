# diep-rl (Danny)

PPO self-play agents for a diep.io-style 1v1, each a self-contained project (its own sim, trainer and tools):

- [booster/](booster/README.md) — the Booster. Best model (`booster/models/polish2_ema.pt`): 84.0% wins against
  all 32 scripted bot classes.
- [dual_barrel/](dual_barrel/README.md) — the Dual Barrel (Machine Gun → Shotgun → Dual Barrel), with its two
  triggers. Tank added to the sim from the diep.io wiki and in-game measurements. Best model
  (`dual_barrel/models/dual18_ema.pt`): **96.6% wins, 3.4% losses** against all 32 scripted bot classes. Weakest:
  Auto Gunner 81%, Sprayer 86%, Factory 88%, Penta Shot 89%.

Win rates are from each project's `python -m diep_rl.scoreboard` (full-strength bots, slow and fast builds; the
Dual Barrel's with 50 games per class per build). They aren't directly comparable: the Dual Barrel's bots are harder (playstyles,
drone bots hiding behind their drones, chasing a lost target), and each project has its own copy of the sim.

Run each project's commands from inside its folder. They share the Python package name `diep_rl`, so don't
`pip install -e` both into one environment.
