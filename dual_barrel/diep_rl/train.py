"""PPO with a self-play opponent pool.

    python -m diep_rl.train --preset duel --workers 20 --run duel1
    python -m diep_rl.train --preset ffa  --workers 20 --run ffa1 --init runs/duel1/latest.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from .configs import GROUPS, PRESETS, opp_group
from .model import Policy, OBS_VERSION, upgrade_checkpoint
from .scripts import STRATEGIES, aim_bin, script_actions, strategy_vector
from .vecenv import DiepVecEnv


# Scripted teacher: always aims at the nearest enemy and fires; how it moves depends on the class (picked by testing
# simple scripts against each class at low skill with full randomization):
#   kite   = move away inside 600            Spike/Landmine/Auto Smasher 100%, Hybrid 62%
#   charge = move straight at it             Auto 5 75%, Skimmer 97%
#   orbit  = circle at ~1100, switching side Destroyer 72%, Annihilator 53%
TEACH_STRATEGY = {38: "kite", 50: "kite", 51: "kite", 25: "kite", 40: "charge", 54: "charge", 10: "orbit", 49: "orbit"}
TEACH_TANKS = set(TEACH_STRATEGY)
_STRAT_ID = {"kite": 0, "charge": 1, "orbit": 2}


def teacher_actions(obs, strat, step_idx, slot_idx, S, n_aim, offsets_deg=None):
    """Teacher action [move, aim, fire] for each state. strat: 0 kite, 1 charge, 2 orbit (tensor per state)."""
    ang = torch.atan2(obs[:, S + 2], obs[:, S + 1])
    d = obs[:, S + 3] * 1000
    def mv(theta):
        return torch.round(torch.remainder(theta, 2 * np.pi) / (np.pi / 4)).long() % 8 + 1
    aim = aim_bin(ang, ang, n_aim, offsets_deg)
    kite = torch.where(d < 600, mv(ang + np.pi), torch.zeros_like(aim))
    charge = mv(ang)
    side = torch.where(((step_idx // 50) + slot_idx) % 2 == 0, 1.0, -1.0)   # switch circling direction every ~4 s
    orbit = torch.where(d < 950, mv(ang + np.pi + side * np.pi / 4),
                        torch.where(d > 1250, mv(ang - side * np.pi / 4), mv(ang + side * np.pi / 2)))
    move = torch.where(strat == 0, kite, torch.where(strat == 1, charge, orbit))
    return torch.stack([move, aim, torch.ones_like(aim)], 1)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="duel", choices=list(PRESETS))
    p.add_argument("--set", action="append", default=[], help='env override, JSON value: --set p_scripted=0.7')
    p.add_argument("--run", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pin-cpus", action="store_true", help="pin worker i to CPU i (Linux taskset)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--total-steps", type=float, default=2e8, help="learner env steps")
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-final", type=float, default=None,
                   help="anneal the learning rate linearly from --lr to this by the last update (default: keep --lr)")
    p.add_argument("--ema", type=float, default=0.0,
                   help="also keep a running average of the weights with this decay per update (e.g. 0.99) and save it "
                        "as ema_latest.pt / ema_<update>.pt next to the normal checkpoints (0 = off)")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--max-grad", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03, help="stop the PPO epoch loop early past this approx KL")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--init", default=None, help="checkpoint to start from (e.g. duel -> ffa)")
    p.add_argument("--reset-aim", action="store_true",
                   help="with --init: start the aim head from scratch (needed when the aim action changes meaning)")
    p.add_argument("--keep-skill", type=int, default=1, help="with --init: start bot difficulty where that run left off (0 = reset to the preset)")
    p.add_argument("--focus", type=int, default=1, help="duel: sample bot classes it loses to more often (0 = uniform)")
    p.add_argument("--class-share", nargs="*", default=[], metavar="TANK=SHARE",
                   help="duel: pin a class to a fixed share of bot games, e.g. 14=0.33 (Penta in a third of them); "
                        "the other classes split the rest as --focus decides")
    p.add_argument("--teach", type=float, default=1.0,
                   help="duel: weight of the scripted teacher (aim at it, fire, back off inside 600) on states vs smasher "
                        "classes that are in finishing practice (0 = off). Switches off with the practice.")
    p.add_argument("--fast-by-tank", nargs="*", default=[], metavar="TANK=SHARE",
                   help="duel: per-class share of games on the fast bot build (default: the preset's fast_build_frac, "
                        "0.5), e.g. 39=0.15 to play Auto Gunner mostly on its slow build")
    p.add_argument("--script-teach", nargs="*", default=[], metavar="TANK=STRATEGY",
                   help="duel: imitate a scripted strategy (diep_rl/scripts.py STRATEGIES) on states vs these classes, "
                        "e.g. 52=charge. Use only where `python -m diep_rl.scripts` shows the script beating the agent.")
    p.add_argument("--script-teach-w", type=float, default=0.5, help="starting weight of the --script-teach loss")
    p.add_argument("--script-teach-until", type=float, default=0.5,
                   help="fraction of the run over which the --script-teach weight falls linearly to 0, so PPO can "
                        "end up better than the script")
    p.add_argument("--finish-practice", type=float, default=0.5,
                   help="duel: for bot classes stuck at the lowest skill with <30%% real wins, this share of their games "
                        "start the bot at 20-60%% HP (0 = off). Switches off per class once it wins 40%% of real games.")
    p.add_argument("--snapshot-every", type=int, default=25, help="updates between opponent-pool snapshots")
    p.add_argument("--pool-size", type=int, default=24)
    p.add_argument("--p-latest", type=float, default=0.4, help="chance a policy opponent is the current weights")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--active-opponents", type=int, default=4, help="past versions in use per rollout (speed)")
    p.add_argument("--rival", default=None, metavar="MODEL",
                   help="duel: also train against the rival's bot (a model name from rikhil/models, e.g. tempo)")
    p.add_argument("--rival-frac", type=float, default=0.3, help="share of bot games played against the rival's bot")
    p.add_argument("--rival-hp", type=float, default=0.1,
                   help="rival's starting HP fraction; +0.1 each time the agent wins >50%% of its last 60 games vs it")
    p.add_argument("--curriculum", type=int, default=1, help="raise bot skill as win rate vs bots rises")
    p.add_argument("--curr-up", type=float, default=0.55, help="raise difficulty above this win rate")
    p.add_argument("--curr-down", type=float, default=0.15, help="lower difficulty below this win rate")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class OpponentPool:
    """Frozen past versions of the learner. Index 0 is always a copy of the current weights."""

    def __init__(self, learner: Policy, size: int, p_latest: float):
        self.models = [copy.deepcopy(learner).eval()]
        self.size, self.p_latest = size, p_latest

    def refresh_latest(self, learner):
        self.models[0].load_state_dict(learner.state_dict())

    def add(self, learner):
        m = copy.deepcopy(learner).eval()
        self.models.append(m)
        if len(self.models) - 1 > self.size:
            # keep the oldest snapshot as a fixed anchor, drop the second oldest
            del self.models[2 if len(self.models) > 2 else 1]

    def choose_active(self, k: int):
        past = list(range(1, len(self.models)))
        self.active = random.sample(past, min(k, len(past)))

    def sample(self) -> int:
        active = getattr(self, "active", None) or list(range(1, len(self.models)))
        if not active or random.random() < self.p_latest:
            return 0
        return random.choice(active)



def step_curriculum(tank_skill: dict, tank_window: dict, by_tank: dict, up: float, down: float, min_games: int = 40) -> list:
    """Per-class difficulty: raise a class's top skill by 0.1 when the agent wins > up against it, lower by 0.05
    when it wins < down. Clears that class's win history on change. Returns human-readable changes."""
    changes = []
    for t, win in tank_window.items():
        if t not in tank_skill or len(win) < min_games:
            continue
        w, old = float(np.mean(win)), tank_skill[t]
        if w > up and old < 1.0:
            tank_skill[t] = round(min(1.0, old + 0.1), 2)
        elif w < down and old > 0.1:
            tank_skill[t] = round(max(0.1, old - 0.05), 2)
        if tank_skill[t] != old:
            win.clear()
            if t in by_tank:
                by_tank[t].clear()
            changes.append(f"{t}:{old:.2f}->{tank_skill[t]:.2f}({w:.0%})")
    return changes

def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cfg = copy.deepcopy(PRESETS[args.preset])
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)

    from .configs import HOLDOUT_TANKS, RIVAL_ID
    if args.rival:
        from .evaluate import rival_patch
        cfg["external"] = dict(rival_patch(args.rival)[0]["external"], frac=args.rival_frac, hp=args.rival_hp)
    if args.fast_by_tank:
        cfg["fast_build_by_tank"] = {k: float(v) for k, v in (kv.split("=", 1) for kv in args.fast_by_tank)}
    script_teach = {int(k): v for k, v in (kv.split("=", 1) for kv in args.script_teach)}
    bad = [v for v in script_teach.values() if v not in STRATEGIES]
    if bad:
        raise SystemExit(f"--script-teach: unknown strategies {bad}; choose from {list(STRATEGIES)}")
    leaked = sorted(set(cfg.get("opponent_tanks", [])) & set(HOLDOUT_TANKS))
    if leaked:
        raise SystemExit(f"opponent_tanks includes held-out validation classes {leaked}; remove them")

    run = Path("runs") / (args.run or f"{args.preset}_{time.strftime('%m%d_%H%M%S')}")
    run.mkdir(parents=True, exist_ok=True)
    env = DiepVecEnv(args.workers, cfg, seed=args.seed, pin_cpus=args.pin_cpus)
    (run / "config.json").write_text(json.dumps({"args": vars(args), "env": env.spec["config"]}, indent=2))
    dev = torch.device(args.device)

    policy = Policy(env.spec["layout"], env.n_move, env.n_aim, hidden=args.hidden, n_fire=env.n_fire).to(dev)
    start_update = 0
    init_skill = None  # bot difficulty per class carried over from the --init run
    if args.init:
        ck = upgrade_checkpoint(torch.load(args.init, map_location=dev))
        policy.load_state_dict(ck["model"])
        print(f"initialised from {args.init}")
        if args.reset_aim:
            torch.nn.init.orthogonal_(policy.aim.weight, 0.01)   # same start as a fresh model: near-uniform aim
            torch.nn.init.zeros_(policy.aim.bias)
            print("aim head reset (aim action changed meaning)")
        if not ck.get("pool_fix"):
            print("WARNING: that checkpoint was trained with the empty-set pooling bug; its weights only fit the broken "
                  "inputs. Training from scratch (no --init) is recommended.", flush=True)
        init_skill = ck.get("bot_skill_by_tank")
        if init_skill is None:  # older checkpoints: take the last logged difficulty from that run's log
            log = Path(args.init).parent / "log.jsonl"
            if log.exists():
                for line in open(log):
                    if '"bot_skill_by_tank"' in line:
                        init_skill = json.loads(line)["bot_skill_by_tank"]
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    ema = copy.deepcopy(policy).eval() if args.ema > 0 else None
    if ema is not None:
        for q in ema.parameters():
            q.requires_grad_(False)
    pool = OpponentPool(policy, args.pool_size, args.p_latest)

    N = env.num_slots
    L = np.nonzero(env.is_learner)[0]
    O = np.nonzero(~env.is_learner)[0]
    NL, T, D = len(L), args.rollout, env.obs_dim
    print(f"{args.workers} workers, {N} slots ({NL} learner), obs_dim {D}, device {dev}, run {run}")

    obs_buf = torch.zeros(T, NL, D, device=dev)
    act_buf = torch.zeros(T, NL, 3, dtype=torch.long, device=dev)
    grp_buf = np.full((T, NL), -1, np.int64)  # opponent group of each learner step (index into GROUPS, -1 unknown)
    teach_buf = torch.full((T, NL), -1, dtype=torch.long, device=dev)  # teacher strategy for this step (-1 = none)
    script_ids = sorted(script_teach)                                   # --script-teach: class -> row of script_P
    script_P = torch.tensor([strategy_vector(script_teach[t]) for t in script_ids] or [[0.0]], device=dev)
    script_buf = torch.full((T, NL), -1, dtype=torch.long, device=dev)  # script row for this step (-1 = none)
    logp_buf = torch.zeros(T, NL, device=dev)
    val_buf = torch.zeros(T, NL, device=dev)
    rew_buf = torch.zeros(T, NL, device=dev)
    done_buf = torch.zeros(T, NL, device=dev)

    obs, ctrl = env.reset()
    opp_model = np.full(N, -1)
    opp_model[O] = [pool.sample() for _ in O]
    # what was each learner slot's opponent this episode? (duel only: slot i+1)
    duel = cfg["mode"] == "duel"
    opp_scripted = ctrl[L + 1].copy() if duel else None
    ep_ret = np.zeros(NL)
    stats = defaultdict(lambda: deque(maxlen=500))
    cur_grp = np.full(NL, -1, np.int64)  # opponent group of the episode each learner slot is in now
    cur_teach = np.full(NL, -1, np.int64)  # ...and the teacher's strategy for that matchup (-1 = not coached)
    cur_script = np.full(NL, -1, np.int64)  # ...and the --script-teach row for it (-1 = none)
    by_tank = defaultdict(lambda: deque(maxlen=100))
    by_tank_build = defaultdict(lambda: deque(maxlen=100))   # "class:slow" / "class:fast" -> recent wins (dashboard only)

    # bot-difficulty curriculum (duel), per opponent class: each class has its own top skill, raised when the
    # agent beats that class (> --curr-up), lowered when it can't (< --curr-down). Unbeatable classes don't hold back the rest.
    skill = list(cfg.get("bot_skill", [1.0, 1.0]))
    tank_skill = {int(t): float(skill[1]) for t in cfg.get("opponent_tanks", [])}
    if init_skill and args.keep_skill:
        for t, v in init_skill.items():
            if int(t) in tank_skill:
                tank_skill[int(t)] = float(v)
        print(f"bot difficulty carried over from {args.init}: mean {np.mean(list(tank_skill.values())):.2f}")
    tank_window = defaultdict(lambda: deque(maxlen=60))
    handicap_by_tank: dict = {}                              # finishing practice: class -> chance of a low-HP start
    teach_set: set = set()                                   # classes the scripted teacher coaches right now
    hc_by_tank = defaultdict(lambda: deque(maxlen=100))      # wins in those practice games (logged, never used to judge)
    if duel and args.curriculum:
        env.set_config({"bot_skill_by_tank": {str(t): s for t, s in tank_skill.items()}})
    pinned = {int(k): float(v) for k, v in (kv.split("=", 1) for kv in args.class_share)}

    def pin_shares(w: dict) -> dict:
        """Rescale so each pinned class gets its fixed share of bot games; the rest keep their relative weights."""
        free = {k: v for k, v in w.items() if int(k) not in pinned}
        rest = max(1e-6, 1.0 - sum(pinned.values()))
        tot = sum(free.values()) or 1.0
        out = {k: round(v / tot * rest, 5) for k, v in free.items()}
        out.update({str(t): s for t, s in pinned.items() if t in tank_skill})
        return out

    opp_w = {}
    if duel and pinned:
        bad = [t for t in pinned if t not in tank_skill]
        if bad or sum(pinned.values()) >= 1:
            raise SystemExit(f"--class-share: {bad} not training opponents, or shares add up to 1 or more")
        opp_w = pin_shares({str(t): 1.2 if args.focus else 1.0 for t in tank_skill})
        env.set_config({"opponent_weights": opp_w})

    num_updates = int(args.total_steps // (T * NL))
    global_step = 0
    t_start = time.time()
    for update in range(start_update, num_updates):
        t0 = time.time()
        if args.lr_final is not None:
            frac = (update - start_update) / max(1, num_updates - 1 - start_update)
            for g in opt.param_groups:
                g["lr"] = args.lr + (args.lr_final - args.lr) * frac
        env_time = 0.0
        pool.choose_active(args.active_opponents)
        # snapshot opponents not in this rollout's active set switch to one that is
        for i in O:
            if opp_model[i] not in [0] + pool.active:
                opp_model[i] = pool.sample()
        for t in range(T):
            obs_t = torch.from_numpy(obs).to(dev)
            actions = np.zeros((N, 3), np.int32)
            with torch.no_grad():
                a, logp, v = policy.act(obs_t[L])
                actions[L] = a.cpu().numpy()
                # policy-controlled opponents, grouped by which snapshot they use
                for mi in np.unique(opp_model[O]):
                    idx = O[(opp_model[O] == mi) & (ctrl[O] == 0)]
                    if len(idx):
                        actions[idx] = pool.models[mi].act(obs_t[idx], with_value=False)[0].cpu().numpy()
            obs_buf[t] = obs_t[L]; act_buf[t] = a; logp_buf[t] = logp; val_buf[t] = v
            grp_buf[t] = cur_grp
            teach_buf[t] = torch.from_numpy(cur_teach).to(dev)
            script_buf[t] = torch.from_numpy(cur_script).to(dev)

            te = time.time()
            obs, rew, info, done, ctrl = env.step(actions)
            env_time += time.time() - te
            rew_buf[t] = torch.from_numpy(rew[L]).to(dev)
            done_buf[t] = torch.from_numpy(done[L].astype(np.float32)).to(dev)
            ep_ret += rew[L]
            for j in np.nonzero(done[L])[0]:
                i = L[j]
                outcome = info[i, 0]
                stats["return"].append(ep_ret[j]); ep_ret[j] = 0
                stats["ep_len_s"].append(info[i, 5] / 25)
                if info.shape[1] >= 10 and duel:
                    stats["ram_taken"].append(info[i, 9])
                    if info.shape[1] >= 13:
                        stats["bullet_dealt"].append(info[i, 11]); stats["bullet_taken"].append(info[i, 12])
                practice = duel and info.shape[1] >= 14 and info[i, 13] > 0 and int(info[i, 4]) != RIVAL_ID
                if practice:   # finishing-practice game: not a real result, keep it out of every win rate and curriculum
                    hc_by_tank[int(info[i, 4])].append(outcome > 0)
                    stats["win_practice"].append(outcome > 0)
                elif duel:
                    kind = "bot" if opp_scripted[j] else "self"
                    stats[f"win_{kind}"].append(outcome > 0)
                    stats[f"loss_{kind}"].append(outcome < 0)
                    g = opp_group(int(info[i, 4]), bool(opp_scripted[j]))
                    stats[f"win@{g}"].append(outcome > 0); stats[f"loss@{g}"].append(outcome < 0)
                    stats[f"draw@{g}"].append(outcome == 0)
                    stats[f"return@{g}"].append(stats["return"][-1]); stats[f"ep_len_s@{g}"].append(info[i, 5] / 25)
                    if info.shape[1] >= 10:
                        stats[f"ram_taken@{g}"].append(info[i, 9])
                    if info.shape[1] >= 13:
                        stats[f"bullet_dealt@{g}"].append(info[i, 11]); stats[f"bullet_taken@{g}"].append(info[i, 12])
                    if opp_scripted[j] and info.shape[1] >= 26:   # bot playstyles (Bots.ts), for the dashboard
                        for tag in (("", "aggressive", "balanced", "passive")[int(info[i, 24])],
                                    ("", "noscreen", "screen")[int(info[i, 25])]):
                            if tag:
                                stats[f"win@{tag}"].append(outcome > 0); stats[f"loss@{tag}"].append(outcome < 0)
                                stats[f"draw@{tag}"].append(outcome == 0)
                    if opp_scripted[j] and info.shape[1] >= 27 and int(info[i, 26]) in (1, 2):   # bot's build
                        bt = ("", "slow", "fast")[int(info[i, 26])]
                        stats[f"win@{bt}"].append(outcome > 0); stats[f"loss@{bt}"].append(outcome < 0)
                        stats[f"draw@{bt}"].append(outcome == 0)
                        by_tank_build[f"{int(info[i, 4])}:{bt}"].append(outcome > 0)
                    if opp_scripted[j]:
                        by_tank[int(info[i, 4])].append(outcome > 0)
                        tank_window[int(info[i, 4])].append(outcome > 0)
                else:
                    stats["score"].append(info[i, 1]); stats["level"].append(info[i, 2]); stats["kills"].append(info[i, 3])
            # new episodes: reassign snapshot opponents
            for i in O[done[O] == 1]:
                opp_model[i] = pool.sample()
            if duel:
                opp_scripted = np.where(done[L] == 1, ctrl[L + 1], opp_scripted)
                if info.shape[1] >= 11:  # who each learner is fighting now (for per-group behaviour stats)
                    cur_grp = np.array([GROUPS.index(opp_group(int(tid), bool(sc))) if tid >= 0 else -1
                                        for tid, sc in zip(info[L, 10], ctrl[L + 1])], np.int64)
                    cur_teach = np.array([_STRAT_ID[TEACH_STRATEGY[int(tid)]] if sc and int(tid) in teach_set else -1
                                          for tid, sc in zip(info[L, 10], ctrl[L + 1])], np.int64)
                    if script_ids:
                        cur_script = np.array([script_ids.index(int(tid)) if sc and int(tid) in script_teach else -1
                                               for tid, sc in zip(info[L, 10], ctrl[L + 1])], np.int64)
            global_step += NL

        # ---- GAE
        with torch.no_grad():
            next_v = policy.act(torch.from_numpy(obs).to(dev)[L])[2]
            adv = torch.zeros_like(rew_buf)
            last = torch.zeros(NL, device=dev)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + args.gamma * nv * nonterm - val_buf[t]
                last = delta + args.gamma * args.gae * nonterm * last
                adv[t] = last
            ret = adv + val_buf

        # ---- behaviour stats: what the policy is doing right now
        with torch.no_grad():
            S = env.spec["layout"]["self"]
            seen = obs_buf[:, :, S] > 0.5                       # nearest enemy tank on screen
            dx, dy = obs_buf[:, :, S + 1], obs_buf[:, :, S + 2]
            if env.spec.get("aim_offsets_deg"):   # relative aim: the action is already the offset from the nearest enemy
                err = torch.tensor(env.spec["aim_offsets_deg"], device=act_buf.device, dtype=torch.float32)[act_buf[:, :, 1]] * (np.pi / 180)
            else:
                aim = act_buf[:, :, 1].float() * (2 * np.pi / env.n_aim)
                err = torch.remainder(aim - torch.atan2(dy, dx) + np.pi, 2 * np.pi) - np.pi
            def _beh(mask):
                vis = seen & mask
                if not mask.any():
                    return {}
                return {
                    "b_enemy_visible": vis.float().sum().item() / mask.float().sum().item(),
                    "b_aim_error_deg": (err.abs()[vis].mean().item() * 180 / np.pi) if vis.any() else None,
                    "b_enemy_dist": (obs_buf[:, :, S + 3][vis].mean().item() * 1000) if vis.any() else None,
                    "b_fire_rate": (act_buf[:, :, 2][mask] > 0).float().mean().item(),
                    "b_idle_rate": (act_buf[:, :, 0][mask] == 0).float().mean().item(),
                }
            behaviour = _beh(torch.ones_like(seen))
            if duel:
                gb = torch.from_numpy(grp_buf).to(dev)
                for gi_, g in enumerate(GROUPS):
                    for k, v in _beh(gb == gi_).items():
                        behaviour[f"{k}@{g}"] = v

        # ---- PPO update
        b_obs, b_act = obs_buf.reshape(-1, D), act_buf.reshape(-1, 3)
        b_logp, b_adv, b_ret, b_val = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
        B = b_obs.shape[0]
        mb = B // args.minibatches
        clipfracs, approx_kl = [], 0.0
        b_strat = teach_buf.reshape(-1)
        b_teach = b_strat >= 0
        if args.teach > 0 and b_teach.any():
            Sx = env.spec["layout"]["self"]
            ar = torch.arange(T * NL, device=dev)
            b_tact = teacher_actions(b_obs, b_strat.clamp(min=0), ar // NL + update * T, ar % NL, Sx, env.n_aim,
                                     env.spec.get("aim_offsets_deg"))
            b_tact[:, 2] *= env.n_fire - 1                     # fire = every trigger
            b_teach = b_teach & (b_obs[:, Sx] > 0.5)          # only when the enemy is on screen
        teach_losses = []
        # --script-teach: weight falls linearly to 0 over the first --script-teach-until of the run
        run_frac = (update - start_update) / max(1, num_updates - start_update)
        sw = args.script_teach_w * max(0.0, 1.0 - run_frac / max(1e-6, args.script_teach_until)) if script_ids else 0.0
        b_srow = script_buf.reshape(-1)
        b_script = (b_srow >= 0) & (b_obs[:, env.spec["layout"]["self"]] > 0.5) if sw > 0 else None
        script_losses = []
        if b_script is not None and b_script.any():
            ar_ = torch.arange(T * NL, device=dev)
            b_sact = torch.zeros(T * NL, 3, dtype=torch.long, device=dev)
            m_ = b_script
            b_sact[m_] = script_actions(b_obs[m_], script_P[b_srow[m_]], ar_[m_] // NL + update * T, ar_[m_] % NL,
                                        env.spec["layout"], env.n_aim, env.spec.get("aim_offsets_deg"))
            b_sact[:, 2] *= env.n_fire - 1                     # fire = every trigger
        for _ in range(args.epochs):
            if approx_kl > args.target_kl:
                break
            perm = torch.randperm(B, device=dev)
            for s in range(0, B, mb):
                i = perm[s:s + mb]
                logp, ent, v = policy.evaluate(b_obs[i], b_act[i])
                ratio = (logp - b_logp[i]).exp()
                a_ = b_adv[i]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                v_clip = b_val[i] + (v - b_val[i]).clamp(-args.clip, args.clip)
                vl = 0.5 * torch.max((v - b_ret[i]) ** 2, (v_clip - b_ret[i]) ** 2).mean()
                loss = pg + args.vf * vl - args.ent * ent.mean()
                if args.teach > 0 and b_teach.any():
                    m = b_teach[i]
                    if m.any():
                        ds = policy.dists(policy.actor(b_obs[i][m]))
                        nll = -sum(d.log_prob(b_tact[i][m][:, k]) for k, d in enumerate(ds))
                        tl = nll.sum() / len(i)                    # averaged over the minibatch: scales with their share
                        loss = loss + args.teach * tl
                        teach_losses.append(nll.mean().item())
                if b_script is not None and b_script.any():
                    m = b_script[i]
                    if m.any():
                        ds = policy.dists(policy.actor(b_obs[i][m]))
                        nll = -sum(d.log_prob(b_sact[i][m][:, k]) for k, d in enumerate(ds))
                        loss = loss + sw * nll.sum() / len(i)
                        script_losses.append(nll.mean().item())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad)
                opt.step()
                clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (logp - b_logp[i])).mean().item()

        if ema is not None:
            with torch.no_grad():
                for e_, p_ in zip(ema.state_dict().values(), policy.state_dict().values()):
                    if e_.dtype.is_floating_point:
                        e_.mul_(args.ema).add_(p_, alpha=1 - args.ema)
                    else:
                        e_.copy_(p_)
        pool.refresh_latest(policy)
        if (update + 1) % args.snapshot_every == 0:
            pool.add(policy)
        if (update + 1) % args.save_every == 0 or update == num_updates - 1:
            ck = {"model": policy.state_dict(), "layout": env.spec["layout"], "n_move": env.n_move,
                  "n_aim": env.n_aim, "n_fire": env.n_fire, "hidden": args.hidden, "env": env.spec["config"], "update": update + 1,
                  "global_step": global_step, "obs_version": OBS_VERSION, "pool_fix": True, "bot_skill_by_tank": {str(t): s for t, s in tank_skill.items()}}
            torch.save(ck, run / "latest.pt")
            torch.save(ck, run / f"ckpt_{update + 1:06d}.pt")
            if ema is not None:  # same checkpoint format with the averaged weights: every tool can load it as is
                ck_e = dict(ck, model=ema.state_dict(), ema_decay=args.ema)
                torch.save(ck_e, run / "ema_latest.pt")
                torch.save(ck_e, run / f"ema_{update + 1:06d}.pt")

        if duel and args.focus and (update + 1) % 10 == 0:
            # more games against classes it loses to: weight = 0.2 + (1 - recent win rate); unknown classes = 1.2
            opp_w = {str(t): round(0.2 + (1.0 - float(np.mean(by_tank[t]))) if len(by_tank.get(t, ())) >= 10 else 1.2, 3)
                     for t in tank_skill}
            if pinned:
                opp_w = pin_shares(opp_w)
            env.set_config({"opponent_weights": opp_w})
        if duel and args.rival and (update + 1) % 10 == 0:
            rw = list(by_tank.get(RIVAL_ID, ()))[-60:]
            if len(rw) >= 60 and np.mean(rw) > 0.5 and cfg["external"]["hp"] < 1.0:
                cfg["external"]["hp"] = round(min(1.0, cfg["external"]["hp"] + 0.1), 2)
                env.set_config({"external": cfg["external"]})
                by_tank[RIVAL_ID].clear()
                print(f"rival: starting HP now {cfg['external']['hp']:.0%}", flush=True)
        if duel and args.curriculum and (update + 1) % 10 == 0:
            changes = step_curriculum(tank_skill, tank_window, by_tank, args.curr_up, args.curr_down)
            for c in changes:                                   # a class's bot got harder: restart its per-build record too
                tid = c.split(":", 1)[0]
                by_tank_build.pop(f"{tid}:slow", None); by_tank_build.pop(f"{tid}:fast", None)
            if changes:
                env.set_config({"bot_skill_by_tank": {str(t): s for t, s in tank_skill.items()}})
                print("curriculum: " + " ".join(changes), flush=True)
        if duel and args.finish_practice > 0 and tank_skill and (update + 1) % 10 == 0:
            # finishing practice for classes stuck at the skill floor that it rarely beats in real (full-HP) games
            floor = min(tank_skill.values())
            new = {}
            for t, sk in tank_skill.items():
                real = by_tank.get(t, ())
                was_on = handicap_by_tank.get(str(t), 0) > 0          # hysteresis: on below 30%, off only at 40%
                stuck = sk <= floor + 1e-6 and len(real) >= 20 and float(np.mean(real)) < (0.40 if was_on else 0.30)
                new[str(t)] = args.finish_practice if stuck else 0.0
            if new != handicap_by_tank:
                on = sorted(int(t) for t, p in new.items() if p > 0)
                was = sorted(int(t) for t, p in handicap_by_tank.items() if p > 0)
                if on != was:
                    print(f"finishing practice on for classes {on}", flush=True)
                handicap_by_tank = new
                env.set_config({"handicap_by_tank": handicap_by_tank})
                teach_set = {int(t) for t, p in new.items() if p > 0 and int(t) in TEACH_TANKS} if args.teach > 0 else set()
                if teach_set:
                    print(f"teacher coaching classes {sorted(teach_set)}", flush=True)

        dt = time.time() - t0
        line = {"update": update + 1, "steps": global_step, "sps": int(T * NL / dt), "env_frac": round(env_time / dt, 2),
                "loss_pi": round(pg.item(), 4),
                "teach_share": round(float(b_teach.float().mean().item()) if args.teach > 0 else 0.0, 4),
                "teach_nll": round(float(np.mean(teach_losses)), 3) if teach_losses else None,
                "script_w": round(sw, 4), "script_share": round(float(b_script.float().mean().item()), 4) if b_script is not None else 0.0,
                "script_nll": round(float(np.mean(script_losses)), 3) if script_losses else None, "loss_v": round(vl.item(), 4), "entropy": round(ent.mean().item(), 3),
                "clipfrac": round(float(np.mean(clipfracs)), 3), "kl": round(approx_kl, 4), "pool": len(pool.models) - 1,
                "lr": float(f"{opt.param_groups[0]['lr']:.3g}"),
                "elapsed_min": round((time.time() - t_start) / 60, 1)}
        line.update({k: round(v, 3) for k, v in behaviour.items() if v is not None})
        line["bot_skill"] = round(float(np.mean(list(tank_skill.values()))), 3) if tank_skill else round(skill[1], 2)
        line["time"] = round(time.time(), 1)
        if duel and args.rival:
            line["rival_hp"] = cfg["external"]["hp"]
        for k, q in stats.items():
            if len(q):
                line[k] = round(float(np.mean(q)), 3)
        if by_tank and (update + 1) % 10 == 0:
            line["win_vs_bot_by_tank"] = {k: round(float(np.mean(v)), 2) for k, v in sorted(by_tank.items()) if len(v) >= 5}
            line["win_vs_bot_by_tank_build"] = {k: round(float(np.mean(v)), 2) for k, v in sorted(by_tank_build.items()) if len(v) >= 5}
            line["bot_skill_by_tank"] = {k: v for k, v in sorted(tank_skill.items())}
            if duel and args.focus:
                line["opp_weight_by_tank"] = opp_w
            if duel and args.finish_practice > 0:
                line["practice_by_tank"] = {t: p for t, p in sorted(handicap_by_tank.items()) if p > 0}
                line["win_practice_by_tank"] = {str(k): round(float(np.mean(v)), 2) for k, v in sorted(hc_by_tank.items()) if len(v) >= 5}
        print(json.dumps(line), flush=True)
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    env.close()


if __name__ == "__main__":
    main()
