"""Env presets. Anything not set here uses the defaults in sim/src/Headless/Env.ts."""

TPS = 25  # server ticks per second

BOOSTER_PATH = [8, 9, 23]  # Flank Guard -> Tri-Angle -> Booster

PENTA_SHOT = 14
# Scripted-bot classes (same as Env.ts DEFAULT_OPPONENT_TANKS). Landmine is id 38 (the engine enum says 37).
OPPONENT_TANKS = [14, 2, 42, 5, 18, 29, 39, 21, 22, 28, 49, 25, 23, 24, 51, 50, 38,
                  12, 26, 52, 17, 48, 34, 35, 33, 32, 40, 43, 54, 55, 10, 20]
# Held-out validation classes: never used as training opponents, and their identity is hidden from the agent.
# Penta Shot used to be held out for the 1v1; it is a normal training class now. diep_rl.validate still tracks Penta.
HOLDOUT_TANKS: list[int] = []

# Opponent groups for stats (match the bots' archetypes in sim/src/Headless/Tanks.ts).
RAM_TANKS = {23, 24, 38, 50, 51}                     # Booster, Fighter, Landmine, Auto Smasher, Spike
DRONE_TANKS = {12, 17, 26, 33, 48, 52, 32, 34, 35}   # drone classes + trappers
GROUPS = ["bullet", "ram", "drone", "self", "rival"]  # "self" = a past copy of the agent; "rival" = the rival's bot
RIVAL_ID = 100                                       # opponent id the sim reports for games vs the rival's bot


def opp_group(tank_id: int, scripted: bool) -> str:
    if not scripted:
        return "self"
    if tank_id == RIVAL_ID:
        return "rival"
    return "ram" if tank_id in RAM_TANKS else "drone" if tank_id in DRONE_TANKS else "bullet"
TRAIN_OPPONENTS = [t for t in OPPONENT_TANKS if t not in HOLDOUT_TANKS]

# Standard FFA map: 22300 x 22300 with 1000 shapes (~2 shapes per million square units). Simulating all of it is
# ~20x slower, and only the patch around the fight matters, so duels use a 6000-9000 patch at the same density.

# Stage 1: 1v1 at level 45 (the match format), standard-map shape density. Opponent = scripted bot (random class/build/skill) or a past snapshot of us.
DUEL = dict(
    mode="duel",
    num_games=16,
    slots_per_game=2,
    learner_slots=1,
    frame_skip=2,
    max_game_ticks=TPS * 90,
    p_scripted=0.5,
    agent_path=BOOSTER_PATH,
    agent_build="0/2/3/0/7/7/7/7",
    agent_priority=["move", "reload", "damage", "pen", "body", "maxhp"],
    mask_class_ids=HOLDOUT_TANKS,   # held-out classes show only their descriptor, never their identity
    ram_tank_ids=sorted(RAM_TANKS),  # rammer bots, for reward draw_vs_ram_hp
    class_dropout=0.25,             # hide an enemy's class 25% of the time so the descriptor gets used
    start_level=[45, 45],
    opponent_start_level=[45, 45],
    arena_size=[5000, 8000],
    shapes=[50, 130],
    # on or near screen: the agent has no memory/minimap, so off-screen spawns mostly became timeout draws.
    # For the live match, agree a close start with --spawn.
    spawn_dist=[600, 2200],
    # 40% of training games start point-blank (300-700 apart) so it practises close fights, where its shots land.
    # Evaluation, validation and videos turn this off so their numbers stay comparable.
    close_start=[0.4, 300, 700],
    # half of gun/sniper/trap/drone bots get the fast glass-cannon build (0/0/0/5/7/7/7/7), half their usual slow one
    fast_build_frac=0.5,
    opponent_tanks=TRAIN_OPPONENTS,
    bot_skill=[0.0, 0.1],  # starting difficulty; train.py raises it as the agent wins (curriculum)
    dr_scale=1.0,
    latency_ticks=[0, 4],
    obs_noise=8,
    obs_drop=0.03,
    # draw < 0 so running out the clock is never a safe strategy
    # aim_boost: small per-step bonus for thrusting at the enemy (max ~0.45 over a full 90 s game)
    # Gunner Booster: paid to close in until it is within range_far units (nothing for getting closer than that),
    # and collisions cost extra on top of the normal damage_taken.
    # A timeout scores exactly like dying from where it stands: draw (-1, the loss) + draw_hp (the HP it still has).
    # Against a scripted rammer, draw_vs_ram_hp also charges the collision penalty on that HP, as if the rammer had
    # rammed it away, so outlasting a rammer costs exactly what being rammed to death would.
    # range_cost: cost per second for every 1000 units beyond range_far. Off (0): at 0.02 (run fix4) it pulled the
    # agent in and finished weaker bots more often, but lost far more to full-strength spread shooters like Penta.
    # The best checkpoint so far (fix3 update 2650) was trained without it.
    reward=dict(win=1, loss=-1, draw=-1.0, draw_vs_ram_hp=True, damage_dealt=1.5, damage_taken=1.0, approach=0.25, aim_boost=0.0004,
                range_far=900, collision=1.0, draw_hp=1.0, hp_net=True, range_cost=0.0),
)

# Stage 2: FFA. Several tanks, shapes, everyone spawns at a random level and levels up through the path.
FFA = dict(
    mode="ffa",
    num_games=4,
    slots_per_game=8,
    learner_slots=2,
    frame_skip=2,
    max_game_ticks=TPS * 60 * 8,
    p_scripted=0.6,
    agent_path=BOOSTER_PATH,
    agent_build="0/2/3/0/7/7/7/7",
    agent_priority=["move", "reload", "damage", "pen", "body", "maxhp"],
    mask_class_ids=HOLDOUT_TANKS,   # held-out classes show only their descriptor, never their identity
    ram_tank_ids=sorted(RAM_TANKS),  # rammer bots, for reward draw_vs_ram_hp
    class_dropout=0.25,             # hide an enemy's class 25% of the time so the descriptor gets used
    start_level=[1, 45],
    opponent_start_level=[1, 45],
    arena_size=[6000, 9000],
    shapes=[150, 320],
    opponent_tanks=TRAIN_OPPONENTS,
    bot_skill=[0.5, 1.0],
    dr_scale=1.0,
    latency_ticks=[0, 4],
    obs_noise=8,
    obs_drop=0.03,
    reward=dict(score=0.5, damage_taken=0.3, kill=0.5, death=-1),
)

# ---- This project's agent: Dual Barrel (sim/tools/add_shotgun_tanks.py adds Shotgun and Dual Barrel to the sim).
# Basic -> Machine Gun -> Shotgun -> Dual Barrel. Two triggers (left / right cannon), so 4 fire choices:
# off / left / right / both. Train from scratch: a Booster checkpoint has a 2-way fire head and can't be --init'ed.
SHOTGUN, DUAL_BARREL = 56, 57
DUAL_PATH = [7, SHOTGUN, DUAL_BARREL]
AGENT = dict(
    agent_path=DUAL_PATH,
    # glass cannon: max bullet speed / penetration / damage / reload, movement 5, nothing in health or body
    agent_build="0/0/0/7/7/7/7/5",
    agent_priority=["reload", "damage", "pen", "bspeed", "move"],
    n_fire=4,
)
# The DUEL and FFA presets above were the Booster's; they become the Dual Barrel's here, so every tool that starts
# from them (train, scoreboard, evaluate, scripts) plays the Dual Barrel.
# aim_relative: aim actions are offsets from the nearest enemy tank on screen (sim Aim.ts), fine near 0. With absolute
# aim the barrel swung 90-180 degrees between shots and volleys went off target: aim only matters when a cannon fires.
AGENT["aim_relative"] = True
DUEL.update(AGENT)
# Rammers: close starts at 900-1200 (2-4 volleys of warning) instead of 300-700, and never closer than 900. Point-blank
# starts against a max-speed rammer left about one volley before contact and taught little. Other classes keep 300-700:
# that is where a shotgun should win.
DUEL["close_start_ram"] = [0.4, 900, 1200]
# 80% of games vs scripted bots, 20% vs itself (the Booster used 50-60% bots): the goal is the 32 bot classes, and
# mirror matches mostly teach it to fight another Dual Barrel.
DUEL["p_scripted"] = 0.8
# No pull toward a preferred distance (approach=0), but a cost for staying out of range: range_cost per second for
# every 1000 units beyond range_far (both alive). 1200 is the top/bottom edge of its screen, past which the enemy can
# drop out of view, and where about a third of a volley still lands. Added after dual1 nearly killed bots, then stood
# still firing at nothing while they got away. aim_boost paid the Booster for thrusting, so it is off.
# Not against scripted rammers (range_cost_skip_ram): they come to it, and keeping away from them is the counter.
# Getting hit costs as much as hitting pays (damage_taken 1.5, was 1.0): with 138 HP, trading hits loses. draw_hp
# follows it, so a timeout still scores exactly like dying where it stands.
# dodge: +0.02 per enemy bullet that was on course to hit it and went past (at most 0.5 per game). Script searches
# against 10 classes all said the same: the scripts that dodge win, the same scripts without dodging lose.
DUEL["reward"] = dict(DUEL["reward"], approach=0.0, range_far=1200, range_cost=0.02, range_cost_skip_ram=True,
                      aim_boost=0.0, damage_taken=1.5, draw_hp=1.5, dodge=0.02, dodge_cap=0.5, dodge_ticks=15,
                      ram_near=800, ram_near_cost=0.02)
# ram_near: against scripted rammers, -0.02 per second for every 100 units closer than 800 (0.1/s at 300 apart). Shooting
# paid at once and getting rammed cost only at contact, so it stood and traded with Spike instead of keeping away.
FFA.update(AGENT)

PRESETS = {"duel": DUEL, "ffa": FFA}
