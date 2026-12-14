"""Does dodging beat a class? The agent keeps its own aim and fire; a scripted override moves it out of the path of
heavy enemy shells (Annihilator/Destroyer-size) about to hit. Compares against the plain agent on the same games.

    python -m diep_rl.dodge_test runs/<run>/latest.pt --opponent Annihilator --fast 0
"""
import argparse, copy
import numpy as np, torch
from diep_rl.vecenv import DiepVecEnv
from diep_rl.configs import DUEL, HOLDOUT_TANKS
from diep_rl.evaluate import load, TANK_NAMES

POS, PD = 1000.0, 17   # obs position scale; features per projectile slot


def mv(theta):
    """World angle -> move action (1..8; 0 is no key)."""
    return int(round((theta % (2 * np.pi)) / (np.pi / 4))) % 8 + 1


def dodge(obs, proj_off, k_proj, t_max, m_max, min_dmg):
    """Move action away from the most urgent heavy shell, or None if nothing heavy is about to hit."""
    best = None
    for k in range(k_proj):
        b = proj_off + k * PD
        if obs[b] < 0.5 or obs[b + 11] < 0.5:        # empty slot, or a drone/trap
            continue
        if obs[b + 10] * 50 < min_dmg:               # light bullet: not worth dodging
            continue
        tca, miss = obs[b + 15] * 75, obs[b + 16] * POS
        if tca <= 0 or tca > t_max or miss > m_max:
            continue
        if best is None or tca < best[0]:
            best = (tca, b)
    if best is None:
        return None
    tca, b = best
    dx, dy, rvx, rvy = obs[b + 1], obs[b + 2], obs[b + 4], obs[b + 5]
    mx, my = dx + rvx * 30 / POS * tca, dy + rvy * 30 / POS * tca   # shell's closest point, relative to us
    if mx * mx + my * my < 1e-6:                                    # dead centre: step perpendicular to its path
        mx, my = -rvy, rvx
    return mv(np.arctan2(-my, -mx))                                  # move away from where it will pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--opponent", default="Annihilator")
    p.add_argument("--fast", type=float, default=0.0, help="share of opponents on the fast build")
    p.add_argument("--skill", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--min-dmg", type=float, default=50, help="only dodge shells doing at least this much per hit")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load(a.ckpt, dev)
    by_name = {n.lower().replace(" ", ""): t for t, n in TANK_NAMES.items()}
    tank = by_name[a.opponent.lower().replace(" ", "")]

    def run(t_max, m_max, hold_fire):
        cfg = copy.deepcopy(ck.get("env", DUEL)); cfg.pop("external", None)
        cfg.update(mode="duel", slots_per_game=2, learner_slots=1, num_games=a.games, p_scripted=1.0,
                   bot_skill=[a.skill, a.skill], dr_scale=0.0, latency_ticks=[2, 2], obs_noise=0, obs_drop=0,
                   class_dropout=0.0, mask_class_ids=HOLDOUT_TANKS, close_start=None, fast_build_frac=a.fast,
                   opponent_tanks=[tank], opponent_weights=None)
        env = DiepVecEnv(a.workers, cfg, seed=4321)
        obs, _ = env.reset()
        lay = env.spec["layout"]
        proj_off = lay["self"] + lay["tanks"][0] * lay["tanks"][1]
        k_proj = lay["proj"][0]
        L = np.nonzero(env.is_learner)[0]
        res, dealt, taken, dodging, steps = [], [], [], 0, 0
        while len(res) < a.episodes:
            act = np.zeros((env.num_slots, 3), np.int32)
            with torch.no_grad():
                act[L] = model.act(torch.from_numpy(obs[L]).to(dev), deterministic=True, with_value=False)[0].cpu().numpy()
            if t_max > 0:
                for i in L:
                    m = dodge(obs[i], proj_off, k_proj, t_max, m_max, a.min_dmg)
                    if m is not None:
                        act[i, 0] = m; dodging += 1
                        if hold_fire:
                            act[i, 2] = 0   # firing thrusts toward the aim, i.e. into the shell
            steps += len(L)
            obs, _, info, done, _ = env.step(act)
            for i in L[done[L] == 1]:
                res.append(info[i, 0]); dealt.append(info[i, 11] + info[i, 8]); taken.append(info[i, 12] + info[i, 9])
        env.close()
        r = np.array(res[:a.episodes])
        return (f"win {np.mean(r > 0):4.0%}  loss {np.mean(r < 0):4.0%}  draw {np.mean(r == 0):4.0%}  "
                f"dealt {np.mean(dealt):4.0f}  taken {np.mean(taken):4.0f}  dodging {dodging / steps:4.0%} of the time")

    print(f"{a.ckpt} vs {a.opponent} (skill {a.skill}, fast {a.fast}), {a.episodes} games each, agent aims and fires")
    for label, t, m, hold in [("agent alone", 0, 0, False),
                              ("dodge  <40 ticks, <80 units", 40, 80, False),
                              ("dodge  <40 ticks, <80 units, hold fire", 40, 80, True),
                              ("dodge  <60 ticks, <150 units, hold fire", 60, 150, True)]:
        print(f"  {label:42s} {run(t, m, hold)}", flush=True)


if __name__ == "__main__":
    main()
