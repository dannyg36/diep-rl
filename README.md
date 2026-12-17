# danny/

PPO self-play agents for a diep.io-style 1v1, each a self-contained project (its own sim, trainer and tools):

- [booster/](booster/README.md) — the Booster. Final model: 81% wins against all 32 scripted bot classes.
- [dual_barrel/](dual_barrel/README.md) — the Dual Barrel (Machine Gun → Shotgun → Dual Barrel), with its two
  triggers. Tank added to the sim from the diep.io wiki and in-game measurements; not trained yet.

Run each project's commands from inside its folder. They share the Python package name `diep_rl`, so don't
`pip install -e` both into one environment.
