"""Record videos of a checkpoint playing 1v1s in the headless sim.

    python -m diep_rl.record runs/duel4/latest.pt                      # 3 games vs random full-strength bots
    python -m diep_rl.record runs/duel4/latest.pt --opponent Triplet Penta --episodes 2
    python -m diep_rl.record runs/duel4/latest.pt --self               # vs a copy of itself

Writes MP4s to <run>/videos/. Needs: pip install pillow imageio-ffmpeg   (or ffmpeg on PATH).
Blue = the agent, red = its opponent. The camera follows the fight.
"""
import json
import argparse
import copy
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import TANK_NAMES, load
from .configs import HOLDOUT_TANKS
from .vecenv import DiepVecEnv

W, H = 1280, 720
SS = 1  # supersampling (2 = smoother edges, ~20x slower to draw; --hq)
TPS = 25

BG, GRID, OUTSIDE = (205, 205, 205), (195, 195, 195), (185, 185, 185)
SIDE = {0: ((0, 178, 225), (0, 133, 168)), 1: ((241, 78, 84), (180, 58, 63)), -1: ((160, 160, 160), (120, 120, 120))}
BARREL = ((153, 153, 153), (114, 114, 114))
SHAPE = {3: ((252, 118, 119), (189, 88, 89)), 4: ((255, 232, 105), (191, 174, 78)), 5: ((118, 141, 252), (88, 105, 189))}
TEXT = (60, 60, 60)


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _tank_id(name):
    if name.lstrip("-").isdigit():
        return int(name)
    by_name = {v.lower().replace(" ", "").replace("-", ""): k for k, v in TANK_NAMES.items()}
    key = name.lower().replace(" ", "").replace("-", "")
    if key == "penta":
        key = "pentashot"
    if key in by_name:
        return by_name[key]
    matches = [v for k, v in by_name.items() if k.startswith(key)]
    if len(matches) == 1:
        return matches[0]
    raise SystemExit(f"{'ambiguous' if matches else 'unknown'} tank {name!r}; classes: {', '.join(sorted(TANK_NAMES.values()))}")


class Encoder:
    def __init__(self, path: Path, fps: float):
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = shutil.which("ffmpeg")
        if not exe:
            raise SystemExit("needs ffmpeg: pip install imageio-ffmpeg")
        self.proc = subprocess.Popen(
            [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(path)],
            stdin=subprocess.PIPE)

    def write(self, img):
        self.proc.stdin.write(img.tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


class Renderer:
    def __init__(self):
        self.cx = self.cy = None
        self.view = 2600.0  # world units across the frame width
        self.font, self.small = _font(22), _font(15)

    def frame(self, st: dict, hud: str, banner: str | None = None):
        from PIL import Image, ImageDraw
        tanks = st["tanks"]
        duel = [t for t in tanks if t["side"] in (0, 1)]
        if duel:
            xs, ys = [t["x"] for t in duel], [t["y"] for t in duel]
            tx, ty = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            spread = max(max(xs) - min(xs), (max(ys) - min(ys)) * W / H)
            tv = max(2600.0, spread * 1.35 + 900)
            if self.cx is None:
                self.cx, self.cy, self.view = tx, ty, tv
            else:  # smooth camera
                self.cx += (tx - self.cx) * 0.2
                self.cy += (ty - self.cy) * 0.2
                self.view += (tv - self.view) * 0.1
        cx, cy = self.cx or 0.0, self.cy or 0.0
        s = W * SS / self.view
        wx = lambda x: (x - cx) * s + W * SS / 2
        wy = lambda y: (y - cy) * s + H * SS / 2

        img = Image.new("RGB", (W * SS, H * SS), OUTSIDE)
        d = ImageDraw.Draw(img)
        a = st["arena"]
        d.rectangle([wx(-a), wy(-a), wx(a), wy(a)], fill=BG)
        step = 50
        x0 = math.floor((cx - self.view / 2) / step) * step
        for gx in np.arange(x0, cx + self.view / 2 + step, step):
            d.line([(wx(gx), 0), (wx(gx), H * SS)], fill=GRID, width=SS)
        vh = self.view * H / W
        y0 = math.floor((cy - vh / 2) / step) * step
        for gy in np.arange(y0, cy + vh / 2 + step, step):
            d.line([(0, wy(gy)), (W * SS, wy(gy))], fill=GRID, width=SS)
        ow = max(2, int(3 * s))

        for x, y, r, sides, ang in st["shapes"]:
            fill, line = SHAPE.get(sides, SHAPE[4])
            pts = [(wx(x + r * math.cos(ang + 2 * math.pi * k / sides)), wy(y + r * math.sin(ang + 2 * math.pi * k / sides)))
                   for k in range(sides)]
            d.polygon(pts, fill=fill, outline=line, width=ow)
        for x, y, r, side in st["proj"]:
            fill, line = SIDE.get(side, SIDE[-1])
            d.ellipse([wx(x - r), wy(y - r), wx(x + r), wy(y + r)], fill=fill, outline=line, width=ow)
        for t in tanks:
            ca, sa = math.cos(t["a"]), math.sin(t["a"])
            for bx, by, bang, ln, bw in t["barrels"]:
                px, py = t["x"] + bx * ca - by * sa, t["y"] + bx * sa + by * ca
                ang = t["a"] + bang
                ux, uy, vx, vy = math.cos(ang) * ln / 2, math.sin(ang) * ln / 2, -math.sin(ang) * bw / 2, math.cos(ang) * bw / 2
                pts = [(wx(px + sx * ux + sy * vx), wy(py + sx * uy + sy * vy)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                d.polygon(pts, fill=BARREL[0], outline=BARREL[1], width=ow)
            fill, line = SIDE.get(t["side"], SIDE[-1])
            r = t["r"]
            d.ellipse([wx(t["x"] - r), wy(t["y"] - r), wx(t["x"] + r), wy(t["y"] + r)], fill=fill, outline=line, width=ow)
            if t["side"] in (0, 1):
                bw2, by2 = r * 1.1, t["y"] + r + 30
                d.rectangle([wx(t["x"] - bw2), wy(by2), wx(t["x"] + bw2), wy(by2) + 6 * SS], fill=(85, 85, 85))
                d.rectangle([wx(t["x"] - bw2), wy(by2), wx(t["x"] - bw2 + 2 * bw2 * max(0, t["hp"])), wy(by2) + 6 * SS],
                            fill=(133, 227, 125))
        img = img.resize((W, H), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        for t in duel:
            label = ("agent · " if t["side"] == 0 else "") + TANK_NAMES.get(t["tank"], str(t["tank"]))
            x, y = (wx(t["x"]) / SS), (wy(t["y"] - t["r"] - 40) / SS)
            d.text((x, y), label, fill=(255, 255, 255), font=self.small, anchor="ms", stroke_width=2, stroke_fill=(60, 60, 60))
        d.rectangle([0, 0, W, 34], fill=(245, 245, 245))
        d.text((12, 17), hud, fill=TEXT, font=self.font, anchor="lm")
        if banner:
            d.rectangle([0, H // 2 - 40, W, H // 2 + 40], fill=(40, 40, 40))
            d.text((W // 2, H // 2), banner, fill=(255, 255, 255), font=_font(40), anchor="mm")
        return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--opponent", nargs="*", default=None, help="tank names/ids to sample from (default: training opponents)")
    p.add_argument("--self", dest="vs_self", action="store_true", help="play against a copy of itself")
    p.add_argument("--vs", default=None, metavar="CKPT", help="play against another checkpoint, e.g. an older one of the same run")
    p.add_argument("--skill", type=float, default=1.0, help="bot skill 0..1 (1 = full strength)")
    p.add_argument("--style", choices=["aggressive", "balanced", "passive"], default=None,
                   help="force the bots' playstyle (default: random, as in training)")
    p.add_argument("--hiding", type=int, choices=[0, 1], default=None,
                   help="drone classes: 1 = always hide behind their drones, 0 = never (default: random)")
    p.add_argument("--deterministic", action="store_true", help="always take the most likely action (default: sample, like training)")
    p.add_argument("--seconds", type=float, default=None, help="cap game length (default: the run's)")
    p.add_argument("--out", default=None, help="output folder (default: <run>/videos)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast", type=float, default=0.0,
                   help="share of gun/drone bots with the fast 0/0/0/5/7/7/7/7 build (0 = usual slow builds, 1 = all fast)")
    p.add_argument("--hq", action="store_true", help="smoother edges (much slower to draw)")
    p.add_argument("--rival", nargs="?", const="tempo", default=None, metavar="MODEL",
                   help="fight the rival Penta bot instead: a model name from the repo's rikhil/models (default tempo) or a path to its .json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    try:
        import PIL  # noqa: F401
    except ImportError:
        raise SystemExit("needs Pillow: pip install pillow imageio-ffmpeg")

    global SS
    if a.hq:
        SS = 2
    torch.set_num_threads(2)  # don't fight the training workers for cores
    dev = torch.device(a.device)
    model, ck = load(a.ckpt, dev)
    vs_model, vs_name = None, None
    if a.vs:
        vs_model, vs_ck = load(a.vs, dev)
        a.vs_self = True  # both tanks are policies: no scripted bot
        vs_name = f"{Path(a.vs).parent.name}-{Path(a.vs).stem.replace('ckpt_', '')} ({vs_ck.get('global_step', 0) / 1e6:.0f}M steps)"
    cfg = copy.deepcopy(ck["env"])
    cfg.pop("external", None)  # a run trained with --rival: no rival games unless asked for
    cfg.update(num_games=1, keep_final_render=True, dr_scale=0.0, latency_ticks=[1, 2], obs_noise=0.0, obs_drop=0.0,
               class_dropout=0.0, close_start=None, fast_build_frac=a.fast,
               p_scripted=0.0 if a.vs_self else 1.0, bot_skill=[a.skill, a.skill])
    if a.opponent:
        cfg["opponent_tanks"] = [_tank_id(n) for n in a.opponent]
    if a.style:
        cfg["bot_style"] = a.style
    if a.hiding is not None:
        cfg["bot_screens"] = bool(a.hiding)
    rival_name = None
    if a.rival:
        from .evaluate import rival_patch
        rp, rival_name = rival_patch(a.rival)
        cfg.update(rp)
    if a.seconds:
        cfg["max_game_ticks"] = int(a.seconds * TPS)
    fps = TPS / cfg.get("frame_skip", 2)

    out = Path(a.out) if a.out else Path(a.ckpt).parent / "videos"
    out.mkdir(parents=True, exist_ok=True)
    step_tag = ck.get("global_step", 0)

    env = DiepVecEnv(1, cfg, seed=a.seed + 99)
    obs, _ = env.reset()
    ctrl = np.zeros(env.num_slots, np.uint8) if a.vs_self else np.r_[0, np.ones(env.num_slots - 1, np.uint8)]
    rend, frames, saved = Renderer(), [], []
    t_start = time.time()
    while len(saved) < a.episodes:
        st = env.render_state(0, 0)
        opp = next((t for t in st["tanks"] if t["side"] == 1), None)
        opp_name = vs_name if vs_name else "itself" if a.vs_self else f"{rival_name} (rival)" if rival_name else TANK_NAMES.get(opp["tank"], "?") if opp else "?"
        hud = f"Dual Barrel agent ({step_tag / 1e6:.0f}M steps) vs {opp_name}" + ("" if a.vs_self or rival_name else f" · bot skill {a.skill:.0%}") \
              + f"   ·   game {len(saved) + 1}/{a.episodes}   ·   {st['tick'] / TPS:4.1f}s"
        frames.append((st, hud))

        with torch.no_grad():
            act = model.act(torch.as_tensor(obs, device=dev), deterministic=a.deterministic, with_value=False)[0]
        act = act.cpu().numpy().astype(np.int32)
        if vs_model is not None:  # slot 1 is the other checkpoint
            with torch.no_grad():
                act[1:] = vs_model.act(torch.as_tensor(obs[1:], device=dev), deterministic=a.deterministic,
                                       with_value=False)[0].cpu().numpy().astype(np.int32)
        obs, rew, info, done, ctrl = env.step(act)

        if done[0]:
            outcome = info[0, 0]
            fin = env.render_state(0, 0, final=True)
            if fin:  # the frame where the game actually ended (killing blow landed, loser at 0 HP)
                frames.append((fin, frames[-1][1].rsplit("·", 1)[0] + f"·  {fin['tick'] / TPS:4.1f}s"))
            dmg = {t["side"]: (t.get("dmgTaken") or {}) for t in frames[-1][0]["tanks"] if t["side"] in (0, 1)}
            def _fmt(d):
                return " ".join(f"{k} {v}" for k, v in d.items() if v) or "none"
            result = "WIN" if outcome > 0 else "LOSS" if outcome < 0 else "DRAW (timeout)"
            path = out / f"{Path(a.ckpt).stem}_{len(saved) + 1:02d}_{result.split()[0].lower()}_vs_{opp_name.replace(' ', '').replace('(', '').replace(')', '')}.mp4"
            enc = Encoder(path, fps)
            rend.cx = None
            for st_, hud_ in frames:
                enc.write(rend.frame(st_, hud_))
            last = frames[-1]
            for _ in range(int(fps * 1.5)):  # hold the result on screen
                enc.write(rend.frame(last[0], last[1], banner=f"{result}  ·  {last[0]['tick'] / TPS:.1f}s  ·  agent took: {_fmt(dmg.get(0, {}))}"))
            enc.close()
            saved.append(path)
            print(f"[{len(saved)}/{a.episodes}] {result:15s} vs {opp_name:14s} {last[0]['tick'] / TPS:5.1f}s -> {path}", flush=True)
            print(f"      damage taken  agent: {_fmt(dmg.get(0, {}))}   |   {opp_name}: {_fmt(dmg.get(1, {}))}", flush=True)
            frames = []
    env.close()
    print(f"done in {time.time() - t_start:.0f}s. Videos in {out}/")


if __name__ == "__main__":
    main()
