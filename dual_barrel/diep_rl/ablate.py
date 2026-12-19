"""Lesion (ablation) and neuron-reading tools for a trained checkpoint.

Four steps, each its own command:

    # 1. record game moments, the same number of games against every class (slow and fast bot builds mixed)
    python -m diep_rl.ablate collect models/dual18_ema.pt --per-class 10 --out ablation/obs.npz

    # 2. method 2 (frozen observations): knock out every unit, one at a time, and measure how much the action
    #    choices change on the recorded moments. No games, minutes on a laptop.
    python -m diep_rl.ablate scan models/dual18_ema.pt --obs ablation/obs.npz --out ablation/scan.csv

    # 3. neuron reading (no ablation): correlate each unit with game quantities taken from the observation
    python -m diep_rl.ablate read models/dual18_ema.pt --obs ablation/obs.npz --out ablation/read.csv

    # 4. method 1 (real games): play with units knocked out and compare against the intact model, same seeds.
    python -m diep_rl.ablate play models/dual18_ema.pt --obs ablation/obs.npz --units proj:all
    python -m diep_rl.ablate play models/dual18_ema.pt --obs ablation/obs.npz --from-scan ablation/scan.csv --top 10 --each

Where a unit can be knocked out (all in the actor; the critic never affects play):
    self    self encoder output                      (256)
    tanks   tank set encoder output, mean | max      (256: units 0-127 are the mean half, 128-255 the max half)
    proj    projectile set encoder output, mean|max  (256)
    shapes  shape set encoder output, mean | max     (256)
    trunk1  trunk hidden layer                       (512)
    final   trunk output after LayerNorm: what the move / aim / fire heads read   (512)

A knocked-out unit is set to its average value over the recorded moments ("mean ablation", the default) or to 0
(--fill zero). Mean ablation removes the information a unit carries without feeding the next layer a value it
never saw in play, which matters most for `final` (it comes out of a LayerNorm, so 0 is not "off").
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .configs import DUEL, HOLDOUT_TANKS, PENTA_SHOT
from .evaluate import TANK_NAMES, load
from .vecenv import DiepVecEnv

LAYERS = ("self", "tanks", "proj", "shapes", "trunk1", "final")
PARTS = ("self", "tanks", "proj", "shapes")          # the four encoder outputs, in the order the trunk reads them
POS = 1000.0                                          # observation position scale (sim/src/Headless/Observation.ts)


def all_classes() -> list[int]:
    t = list(DUEL["opponent_tanks"])
    return t + [x for x in list(HOLDOUT_TANKS) + [PENTA_SHOT] if x not in t]


def tank_name(t: int) -> str:
    return TANK_NAMES.get(int(t), str(int(t)))


# ------------------------------------------------------------------ the actor, split where units can be knocked out

def layer_module(model, layer: str):
    a = model.actor
    return {"self": a.self_enc, "tanks": a.enc["tanks"], "proj": a.enc["proj"], "shapes": a.enc["shapes"],
            "trunk1": a.trunk[1], "final": a.out_norm}[layer]


def layer_sizes(model) -> dict[str, int]:
    a = model.actor
    return {"self": a.self_enc[-2].out_features, **{n: a.enc[n].out_dim for n in ("tanks", "proj", "shapes")},
            "trunk1": a.trunk[0].out_features, "final": a.out_dim}


def encoder_parts(model, x):
    """The four encoder outputs [self, tanks, proj, shapes] for a batch of observations (same as Body.forward)."""
    a = model.actor
    o = a.self_dim
    parts = [a.self_enc(x[:, :o])]
    for name, k, f in a.sets:
        parts.append(a.enc[name](x[:, o:o + k * f].reshape(-1, k, f)))
        o += k * f
    return parts


def parts_to_trunk1(model, parts):
    a = model.actor
    return a.trunk[1](a.trunk[0](a.norm(torch.cat(parts, -1))))


def trunk1_to_final(model, z1):
    a = model.actor
    return a.out_norm(a.trunk[3](a.trunk[2](z1)))


def head_logp(model, h):
    return [torch.log_softmax(head(h), -1) for head in (model.move, model.aim, model.fire)]


@torch.no_grad()
def capture(model, obs: np.ndarray, dev, bs: int = 4096) -> dict[str, torch.Tensor]:
    """Activations of every ablatable layer for all recorded moments (kept on the CPU)."""
    out = defaultdict(list)
    for s in range(0, len(obs), bs):
        x = torch.from_numpy(obs[s:s + bs].astype(np.float32)).to(dev)
        parts = encoder_parts(model, x)
        z1 = parts_to_trunk1(model, parts)
        h = trunk1_to_final(model, z1)
        for name, v in zip(PARTS, parts):
            out[name].append(v.cpu())
        out["trunk1"].append(z1.cpu())
        out["final"].append(h.cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def suffix_logp(model, acts: dict, layer: str, value: torch.Tensor, dev):
    """Head log-probs when `layer`'s activations are replaced by `value` and everything above is recomputed."""
    if layer == "final":
        return head_logp(model, value.to(dev))
    if layer == "trunk1":
        return head_logp(model, trunk1_to_final(model, value.to(dev)))
    parts = [(value if n == layer else acts[n]).to(dev) for n in PARTS]
    return head_logp(model, trunk1_to_final(model, parts_to_trunk1(model, parts)))


def fill_values(acts: dict, mode: str) -> dict[str, torch.Tensor]:
    return {k: (v.mean(0) if mode == "mean" else torch.zeros(v.shape[1])) for k, v in acts.items()}


def load_obs(path: str, max_samples: int | None = None, seed: int = 0):
    d = np.load(path)
    obs, tank = d["obs"], d["tank"]
    if max_samples and len(obs) > max_samples:
        keep = np.sort(np.random.default_rng(seed).choice(len(obs), max_samples, replace=False))
        obs, tank = obs[keep], tank[keep]
    return obs, tank


# ------------------------------------------------------------------ games

def match_cfg(ck, tanks, fast: float, games: int) -> dict:
    """Match conditions, as in scoreboard.py: full-strength bots, no randomization, normal starts."""
    cfg = copy.deepcopy(ck.get("env", DUEL))
    cfg.pop("external", None)
    cfg.pop("bot_skill_by_tank", None)
    cfg.update(mode="duel", slots_per_game=2, learner_slots=1, num_games=games, p_scripted=1.0, bot_skill=[1.0, 1.0],
               dr_scale=0.0, latency_ticks=[2, 2], obs_noise=0, obs_drop=0, class_dropout=0.0, close_start=None,
               fast_build_frac=fast, handicap_by_tank={}, opponent_weights=None, opponent_tanks=list(tanks))
    return cfg


@torch.no_grad()
def run_games(model, ck, dev, a, tanks: list[int], seed: int, collect_every: int = 0) -> dict:
    """Play until every class in `tanks` has a.per_class finished games, with the model's most likely action.
    Returns per-game results, behaviour totals and (if collect_every) every collect_every-th step's observations."""
    env = DiepVecEnv(a.workers, match_cfg(ck, tanks, a.fast, a.games), seed=seed)
    obs, _ = env.reset()
    L = np.nonzero(env.is_learner)[0]
    S = env.spec["layout"]["self"]
    offs = env.spec.get("aim_offsets_deg")
    offs = np.abs(np.asarray(offs, np.float32)) if offs else None
    cur = np.full(len(L), -1)                     # opponent class of each learner's current game
    games, by_tank = [], defaultdict(int)
    beh = defaultdict(float)
    keep_obs, keep_tank = [], []
    remaining, step = set(tanks), 0
    while remaining:
        o = obs[L]
        act_l = model.act(torch.from_numpy(o).to(dev), deterministic=True, with_value=False)[0].cpu().numpy()
        if collect_every and step % collect_every == 0 and (cur >= 0).any():
            k = cur >= 0
            keep_obs.append(o[k].astype(np.float16))
            keep_tank.append(cur[k].astype(np.int16))
        vis = o[:, S] > 0.5                       # nearest enemy tank on screen
        beh["steps"] += len(L)
        beh["visible"] += vis.sum()
        beh["fire"] += (act_l[:, 2] > 0).sum()
        beh["idle"] += (act_l[:, 0] == 0).sum()
        if vis.any():
            beh["dist"] += (o[vis, S + 3] * POS).sum()
            if offs is not None:                  # relative aim: the action is the offset from the nearest enemy
                beh["aim_err"] += offs[act_l[vis, 1]].sum()
            else:
                aim = act_l[vis, 1] * (2 * np.pi / env.n_aim)
                err = np.remainder(aim - np.arctan2(o[vis, S + 2], o[vis, S + 1]) + np.pi, 2 * np.pi) - np.pi
                beh["aim_err"] += np.degrees(np.abs(err)).sum()
        act = np.zeros((env.num_slots, 3), np.int32)
        act[L] = act_l
        obs, _, info, done, _ = env.step(act)
        step += 1
        if info.shape[1] > 10:
            cur = info[L, 10].astype(int)
        for i in L[done[L] == 1]:
            t = int(info[i, 4])
            by_tank[t] += 1
            games.append(dict(tank=t, outcome=float(info[i, 0]), dealt=float(info[i, 11] + info[i, 8]),
                              taken=float(info[i, 12] + info[i, 9])))
            if t in remaining and by_tank[t] >= a.per_class:
                remaining.discard(t)
                if remaining:
                    env.set_config({"opponent_tanks": sorted(remaining)})
    env.close()
    res = dict(games=games, beh=dict(beh))
    if collect_every:
        res["obs"] = np.concatenate(keep_obs) if keep_obs else np.zeros((0, env.obs_dim), np.float16)
        res["tank"] = np.concatenate(keep_tank) if keep_tank else np.zeros(0, np.int16)
    return res


def summarize(res: dict) -> dict:
    g, b = res["games"], res["beh"]
    r = np.array([x["outcome"] for x in g])
    per = defaultdict(list)
    for x in g:
        per[x["tank"]].append(x["outcome"])
    vis = max(b.get("visible", 0), 1)
    return dict(
        n=len(r), win=float(np.mean(r > 0)), loss=float(np.mean(r < 0)), draw=float(np.mean(r == 0)),
        dealt=float(np.mean([x["dealt"] for x in g])), taken=float(np.mean([x["taken"] for x in g])),
        enemy_visible=b.get("visible", 0) / max(b.get("steps", 1), 1),
        aim_err_deg=b.get("aim_err", 0) / vis, enemy_dist=b.get("dist", 0) / vis,
        fire_rate=b.get("fire", 0) / max(b.get("steps", 1), 1), idle_rate=b.get("idle", 0) / max(b.get("steps", 1), 1),
        per_class={tank_name(t): float(np.mean(np.array(v) > 0)) for t, v in per.items()})


# ------------------------------------------------------------------ commands

def cmd_collect(a, dev):
    model, ck = load(a.ckpt, dev)
    tanks = all_classes()
    t0 = time.time()
    print(f"collecting: {len(tanks)} classes x {a.per_class} games, every {a.every}th step...", flush=True)
    res = run_games(model, ck, dev, a, tanks, a.seed, collect_every=a.every)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=res["obs"], tank=res["tank"], ckpt=str(a.ckpt))
    counts = defaultdict(int)
    for t in res["tank"]:
        counts[int(t)] += 1
    print(f"{len(res['obs'])} moments from {len(res['games'])} games in {(time.time() - t0) / 60:.1f} min -> {out}")
    print("moments per class: " + ", ".join(f"{tank_name(t)} {n}" for t, n in sorted(counts.items(), key=lambda kv: kv[1])))


@torch.no_grad()
def cmd_scan(a, dev):
    model, _ = load(a.ckpt, dev)
    obs, tank = load_obs(a.obs, a.max_samples, a.seed)
    acts = capture(model, obs, dev)
    fills = fill_values(acts, a.fill)
    base = suffix_logp(model, acts, "final", acts["final"], dev)
    base_p = [lp.exp() for lp in base]
    base_arg = [lp.argmax(-1) for lp in base]
    classes = np.unique(tank)
    cls_idx = {int(c): torch.from_numpy(np.nonzero(tank == c)[0]).to(dev) for c in classes}

    def effect(layer, value):
        lp = suffix_logp(model, acts, layer, value, dev)
        kl = [(bp * (b - l)).sum(-1) for bp, b, l in zip(base_p, base, lp)]          # KL(intact || ablated), per head
        chg = [(l.argmax(-1) != ba).float() for l, ba in zip(lp, base_arg)]           # most likely action changed
        total = kl[0] + kl[1] + kl[2]
        per_cls = {c: total[i].mean().item() for c, i in cls_idx.items()}
        worst = max(per_cls, key=per_cls.get)
        return dict(kl_move=kl[0].mean().item(), kl_aim=kl[1].mean().item(), kl_fire=kl[2].mean().item(),
                    kl_total=total.mean().item(), chg_move=chg[0].mean().item(), chg_aim=chg[1].mean().item(),
                    chg_fire=chg[2].mean().item(), worst_class=tank_name(worst), worst_class_kl=per_cls[worst])

    rows = []
    layers = a.layers or list(LAYERS)
    t0 = time.time()
    for layer in layers:
        X = acts[layer]
        rows.append(dict(layer=layer, unit="all", **effect(layer, fills[layer].expand_as(X).clone())))
        for u in range(X.shape[1]):
            v = X.clone()
            v[:, u] = fills[layer][u]
            rows.append(dict(layer=layer, unit=u, **effect(layer, v)))
        print(f"  {layer}: {X.shape[1]} units done ({time.time() - t0:.0f} s)", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: -r["kl_total"])
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(obs)} moments, {a.fill} ablation -> {out}")
    print("\nwhole layers knocked out (share of moments where the most likely action changed):")
    for r in [r for r in rows if r["unit"] == "all"]:
        print(f"  {r['layer']:>6}: move {r['chg_move']:5.1%}  aim {r['chg_aim']:5.1%}  fire {r['chg_fire']:5.1%}"
              f"   (KL {r['kl_total']:.3f}, most affected vs {r['worst_class']})")
    print(f"\ntop {a.show} single units:")
    for r in [r for r in rows if r["unit"] != "all"][:a.show]:
        print(f"  {r['layer']:>6}:{r['unit']:<4} move {r['chg_move']:5.1%}  aim {r['chg_aim']:5.1%}  "
              f"fire {r['chg_fire']:5.1%}   KL {r['kl_total']:.4f}   most affected vs {r['worst_class']}")


def labels(obs: np.ndarray, tank: np.ndarray, layout: dict) -> dict[str, np.ndarray]:
    """Game quantities read straight from the observation (NaN where undefined, e.g. no enemy on screen)."""
    obs = obs.astype(np.float32)
    S = layout["self"]
    kt, ft = layout["tanks"]
    kp, fp = layout["proj"]
    p0 = S + kt * ft
    pr = obs[:, p0:p0 + kp * fp].reshape(-1, kp, fp)
    present = pr[:, :, 0] > 0.5
    on_course = present & (pr[:, :, 16] <= 0.0) & (pr[:, :, 15] < 25 / 75)  # will touch it within ~1 s if nobody moves
    vis = obs[:, S] > 0.5
    nan = np.full(len(obs), np.nan, np.float32)
    lab = {
        "self_hp": obs[:, 0],
        "self_speed": np.hypot(obs[:, 2], obs[:, 3]),
        "near_wall": (obs[:, 8:12].min(1) < 0.25).astype(np.float32),     # within 500 units of the arena edge
        "time_left": obs[:, 17],
        "left_cannon_ready": obs[:, S - 2],
        "right_cannon_ready": obs[:, S - 1],
        "enemy_visible": vis.astype(np.float32),
        "enemy_dist": np.where(vis, obs[:, S + 3] * POS, nan),
        "enemy_hp": np.where(vis, obs[:, S + 8], nan),
        "enemy_closing": np.where(vis, -(obs[:, S + 1] * obs[:, S + 4] + obs[:, S + 2] * obs[:, S + 5])
                                  / np.maximum(obs[:, S + 3], 1e-3), nan),
        "n_projectiles": present.sum(1).astype(np.float32),
        "n_drones": (present & (pr[:, :, 12] > 0.5)).sum(1).astype(np.float32),
        "hit_incoming_1s": on_course.any(1).astype(np.float32),
    }
    for t in np.unique(tank):
        lab[f"vs_{tank_name(t).replace(' ', '_')}"] = (tank == t).astype(np.float32)
    return lab


def corr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson r of every column of X with y, over the rows where y is defined."""
    m = ~np.isnan(y)
    if m.sum() < 50 or np.std(y[m]) == 0:
        return np.zeros(X.shape[1])
    Xm, ym = X[m], y[m]
    Xc, yc = Xm - Xm.mean(0), ym - ym.mean()
    return (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-9)


def cmd_read(a, dev):
    model, ck = load(a.ckpt, dev)
    obs, tank = load_obs(a.obs, a.max_samples, a.seed)
    acts = capture(model, obs, dev)
    lab = labels(obs, tank, ck["layout"])
    rows = []
    for layer in a.layers or ["final", "trunk1"]:
        X = acts[layer].numpy()
        R = np.stack([corr(X, y) for y in lab.values()], 1)          # [units, labels]
        names = list(lab)
        for u in range(X.shape[1]):
            order = np.argsort(-np.abs(R[u]))
            rows.append(dict(layer=layer, unit=u, dead=bool(X[:, u].std() < 1e-4),
                             best=names[order[0]], r=round(float(R[u, order[0]]), 3),
                             second=names[order[1]], r2=round(float(R[u, order[1]]), 3)))
        print(f"\n{layer}: strongest unit for each quantity (|r| near 1 = that unit tracks it on its own)")
        for j, n in enumerate(names):
            top = np.argsort(-np.abs(R[:, j]))[:3]
            print(f"  {n:>22}: " + "  ".join(f"{layer}:{u} r={R[u, j]:+.2f}" for u in top))
        clean = sum(1 for r in rows if r["layer"] == layer and abs(r["r"]) >= a.clean)
        print(f"  units with |r| >= {a.clean} for some quantity: {clean} / {X.shape[1]}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out}")


def parse_specs(a) -> list[dict[str, list[int] | str]]:
    """Which units to knock out, as a list of ablations; each ablation is {layer: [units] or 'all'}."""
    spec = defaultdict(list)
    for s in a.units or []:
        layer, _, us = s.partition(":")
        if layer not in LAYERS:
            raise SystemExit(f"unknown layer {layer}; one of {', '.join(LAYERS)}")
        spec[layer] = "all" if us == "all" else spec[layer] + [int(u) for u in us.split(",") if u]
    if a.from_scan:
        with open(a.from_scan) as fh:
            picked = [r for r in csv.DictReader(fh) if r["unit"] != "all"][:a.top]
        for r in picked:
            if spec[r["layer"]] != "all":
                spec[r["layer"]].append(int(r["unit"]))
    spec = {k: v for k, v in spec.items() if v}
    if not spec:
        raise SystemExit("nothing to knock out: give --units layer:u1,u2 (or layer:all) and/or --from-scan")
    if not a.each:
        return [spec]
    return [{k: "all"} if v == "all" else {k: [u]} for k, v in spec.items() for u in (v if v != "all" else [0])]


def install(model, spec: dict, fills: dict, dev) -> list:
    hooks = []
    for layer, units in spec.items():
        val = fills[layer].to(dev)
        idx = torch.arange(len(val), device=dev) if units == "all" else torch.tensor(units, device=dev)

        def hook(_m, _inp, out, idx=idx, val=val):
            out = out.clone()
            out[..., idx] = val[idx].to(out.dtype)
            return out
        hooks.append(layer_module(model, layer).register_forward_hook(hook))
    return hooks


def spec_name(spec: dict) -> str:
    return " + ".join(f"{k}:{'all' if v == 'all' else ','.join(map(str, v))}" for k, v in spec.items())


def cmd_play(a, dev):
    model, ck = load(a.ckpt, dev)
    if a.fill == "mean":
        if not a.obs:
            raise SystemExit("--fill mean needs --obs (the collect file) to know each unit's average; or use --fill zero")
        fills = fill_values(capture(model, load_obs(a.obs, a.max_samples, a.seed)[0], dev), "mean")
    else:
        fills = {k: torch.zeros(n) for k, n in layer_sizes(model).items()}
    tanks = all_classes()
    if a.opponent:
        by_name = {n.lower().replace(" ", ""): t for t, n in TANK_NAMES.items()}
        tanks = [by_name[n.lower().replace(" ", "")] for n in a.opponent]
    specs = parse_specs(a)
    print(f"{len(tanks)} classes x {a.per_class} games per run, {len(specs)} ablation(s) + the intact model", flush=True)

    t0 = time.time()
    base = summarize(run_games(model, ck, dev, a, tanks, a.seed))
    print(f"intact: win {base['win']:.1%}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    results = []
    for spec in specs:
        hooks = install(model, spec, fills, dev)
        try:
            r = summarize(run_games(model, ck, dev, a, tanks, a.seed))
        finally:
            for h in hooks:
                h.remove()
        results.append(dict(ablation=spec_name(spec), **r))
        print(f"\n== {spec_name(spec)} ({a.fill})")
        for k, fmt in [("win", "{:.1%}"), ("loss", "{:.1%}"), ("dealt", "{:.0f}"), ("taken", "{:.0f}"),
                       ("aim_err_deg", "{:.1f}"), ("enemy_dist", "{:.0f}"), ("enemy_visible", "{:.1%}"),
                       ("fire_rate", "{:.1%}"), ("idle_rate", "{:.1%}")]:
            print(f"  {k:>14}: {fmt.format(base[k]):>7} -> {fmt.format(r[k]):>7}")
        drops = sorted(((r["per_class"].get(c, 0) - w, c) for c, w in base["per_class"].items()))[:a.show]
        print("  biggest win-rate drops: " + ", ".join(f"{c} {d:+.0%}" for d, c in drops))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(ckpt=str(a.ckpt), fill=a.fill, per_class=a.per_class,
                                       intact=base, ablations=results), indent=1))
        print(f"\n-> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, games=True):
        sp.add_argument("ckpt")
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sp.add_argument("--seed", type=int, default=777)
        if games:
            sp.add_argument("--per-class", type=int, default=10, help="finished games per opponent class")
            sp.add_argument("--workers", type=int, default=4)
            sp.add_argument("--games", type=int, default=16, help="games per worker")
            sp.add_argument("--fast", type=float, default=0.5, help="share of gun/drone bots with the fast build")

    c = sub.add_parser("collect", help="record game moments (equal games per class)")
    common(c)
    c.add_argument("--every", type=int, default=8, help="keep every Nth policy step (8 = about every 0.6 s)")
    c.add_argument("--out", default="ablation/obs.npz")

    s = sub.add_parser("scan", help="method 2: knock out each unit on the recorded moments")
    common(s, games=False)
    s.add_argument("--obs", required=True)
    s.add_argument("--layers", nargs="*", choices=LAYERS, help=f"default: all of {', '.join(LAYERS)}")
    s.add_argument("--fill", choices=["mean", "zero"], default="mean")
    s.add_argument("--max-samples", type=int, default=30000)
    s.add_argument("--show", type=int, default=25)
    s.add_argument("--out", default="ablation/scan.csv")

    r = sub.add_parser("read", help="correlate each unit with game quantities (no ablation)")
    common(r, games=False)
    r.add_argument("--obs", required=True)
    r.add_argument("--layers", nargs="*", choices=LAYERS, help="default: final trunk1")
    r.add_argument("--max-samples", type=int, default=30000)
    r.add_argument("--clean", type=float, default=0.7, help="|r| that counts as a unit tracking one quantity")
    r.add_argument("--out", default="ablation/read.csv")

    g = sub.add_parser("play", help="method 1: real games with units knocked out, vs the intact model")
    common(g)
    g.add_argument("--obs", help="the collect file (for mean ablation)")
    g.add_argument("--units", nargs="*", help="e.g. proj:all  final:12,40  trunk1:7")
    g.add_argument("--from-scan", help="take the top single units from a scan.csv")
    g.add_argument("--top", type=int, default=10)
    g.add_argument("--each", action="store_true", help="knock out each unit (or layer) on its own, not all together")
    g.add_argument("--fill", choices=["mean", "zero"], default="mean")
    g.add_argument("--max-samples", type=int, default=30000)
    g.add_argument("--opponent", nargs="*", help="only these classes, by name")
    g.add_argument("--show", type=int, default=5)
    g.add_argument("--out", default="ablation/play.json")

    a = p.parse_args()
    dev = torch.device(a.device)
    {"collect": cmd_collect, "scan": cmd_scan, "read": cmd_read, "play": cmd_play}[a.cmd](a, dev)


if __name__ == "__main__":
    main()
