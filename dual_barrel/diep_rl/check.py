"""Sanity check for the training machine: is everything on the latest code, built, and running with the right settings?

    cd ~/diep-rl/danny && source .venv/bin/activate && python -m diep_rl.check
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # dual_barrel/
OK, BAD, WARN = "\033[32m OK \033[0m", "\033[31mFAIL\033[0m", "\033[33mWARN\033[0m"
problems = 0


def say(status, msg, fix=None):
    global problems
    if status == BAD:
        problems += 1
    print(f"[{status}] {msg}")
    if fix and status != OK:
        print(f"        fix: {fix}")


def sh(cmd, cwd=ROOT):
    try:
        return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def main():
    print(f"== diep-rl check ({time.strftime('%H:%M:%S')})\n")

    # ---- 1. code
    print("-- code")
    sh("git fetch -q origin")
    head, remote = sh("git rev-parse HEAD"), sh("git rev-parse origin/main")
    behind = sh("git rev-list --count HEAD..origin/main") or "?"
    say(OK if head and head == remote else BAD, f"git: on {head[:7]}, origin/main is {remote[:7]} ({behind} commits behind)",
        "git pull")
    dirty = sh("git status --porcelain -- . ':!runs'")
    say(OK if not dirty else WARN, "no local edits in dual_barrel/" if not dirty else f"local edits:\n{dirty}",
        "these will block or conflict with git pull; commit them on the Mac instead")
    sys.path.insert(0, str(ROOT))
    try:
        from diep_rl import model, configs
        say(OK if getattr(model, "OBS_VERSION", 1) >= 2 else BAD, f"python code has obs version {getattr(model, 'OBS_VERSION', 1)} (need 2)", "git pull")
        r = configs.DUEL["reward"]
        want = dict(damage_dealt=1.5, draw=-1.0, draw_vs_ram_hp=True, draw_hp=1.0, hp_net=True, collision=1.0, range_far=900, range_cost=0.0)
        off = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
        say(OK if not off else BAD, "duel rewards are the latest" if not off else f"duel rewards differ: {off}", "git pull")
    except Exception as e:
        say(BAD, f"can't import diep_rl: {e}", "activate the venv: source .venv/bin/activate")

    # ---- 2. sim build
    print("\n-- simulator build")
    lib, src = ROOT / "sim/lib/Headless/main.js", ROOT / "sim/src/Headless"
    if not lib.exists():
        say(BAD, "sim not built", "cd sim && npx tsup")
    else:
        newest_src = max(p.stat().st_mtime for p in src.glob("*.ts"))
        fresh = lib.stat().st_mtime >= newest_src - 1
        built = lib.read_text(errors="ignore")
        has_desc = "tankDescriptor" in built and "close_start" in built and "3/10/10/0/0/0/0/10" in built and "0/0/0/5/7/7/7/7" in built and "fast_build_frac" in built and "RIVAL_ID" in built
        say(OK if fresh and has_desc else BAD,
            "sim build is up to date" if fresh and has_desc else "sim build is older than its source (or missing descriptors)",
            "cd sim && npx tsup   (then restart training: running workers keep the old build)")
        if fresh and has_desc:
            age = time.time() - lib.stat().st_mtime
            print(f"        built {age / 60:.0f} min ago")

    # ---- 3. processes
    print("\n-- processes")
    ps = sh("ps -eo pid,args", cwd=None).splitlines()
    procs = lambda pat: [l.strip() for l in ps if pat in l and "diep_rl.check" not in l and "grep" not in l]
    train = procs("diep_rl.train")
    run = None
    if not train:
        say(BAD, "no training running", "start it in the training window")
    else:
        say(OK if len(train) == 1 else BAD, f"{len(train)} training process(es)", "kill the older one: kill <PID>")
        for t in train:
            print("        " + t[:200])
        a = train[-1].split()
        if "--run" in a:
            run = a[a.index("--run") + 1]
    val = procs("diep_rl.validate")
    if run:
        mine = [v for v in val if f"runs/{run}" in v]
        say(OK if mine else WARN, f"validation watching runs/{run}" if mine else f"no validation watching runs/{run}",
            f"python -m diep_rl.validate runs/{run} --watch")
        stale = [v for v in val if f"runs/{run}" not in v]
        if stale:
            say(WARN, f"validation running for an old run: {stale[0][:120]}", "Ctrl-c it, it wastes GPU/CPU")
    say(OK if procs("dashboard/server.py") else WARN, "dashboard server running" if procs("dashboard/server.py") else "dashboard not running",
        "python dashboard/server.py")
    extra = procs("diep_rl.record") + procs("diep_rl.play") + procs("diep_rl.bots") + procs("Headless/serve.js")
    if extra:
        say(WARN, f"{len(extra)} other diep process(es) running (record/play/bots/server) take CPU from training")

    # ---- 4. the run's settings
    if run:
        print(f"\n-- run {run}")
        d = ROOT / "runs" / run
        cfg_p = d / "config.json"
        if not cfg_p.exists():
            say(BAD, f"{cfg_p} missing (just started?)")
        else:
            cfg = json.loads(cfg_p.read_text())
            env, args = cfg["env"], cfg["args"]
            r = env.get("reward", {})
            checks = [
                ("agent build 0/2/3/0/7/7/7/7", env.get("agent_build") == "0/2/3/0/7/7/7/7"),
                ("timeout = dying (vs rammers: = being rammed to death)", r.get("draw") == -1.0 and r.get("draw_vs_ram_hp") is True and r.get("draw_hp") == 1.0 and bool(env.get("ram_tank_ids"))),
                ("damage scored net of healing", r.get("hp_net") is True),
                ("damage dealt reward 1.5", r.get("damage_dealt") == 1.5),
                ("40% of games start close (300-700 apart)", (env.get("close_start") or [0])[0] > 0),
                ("half of gun/drone bots use the fast build", env.get("fast_build_frac") == 0.5),
                ("range cost off (as the best checkpoint, fix3/2650, was trained)", not r.get("range_cost")),
                ("collision penalty on", (r.get("collision") or 0) > 0),
                ("Penta Shot is a training opponent", 14 in env.get("opponent_tanks", []) and 14 not in (env.get("mask_class_ids") or [])),
                ("class dropout on", (env.get("class_dropout") or 0) > 0),
                ("focus on losing matchups", args.get("focus", 0) == 1),
                ("Penta Shot pinned to a big share of bot games (--class-share 14=...)",
                 any(kv.startswith("14=") and float(kv.split("=")[1]) >= 0.2 for kv in args.get("class_share") or [])),
                ("learning rate anneals (--lr-final)", args.get("lr_final") is not None),
                ("weight averaging on (--ema)", (args.get("ema") or 0) > 0),
                ("finishing practice on", (args.get("finish_practice") or 0) > 0),
            ]
            for name, good in checks:
                say(OK if good else BAD, name, "restart training after git pull + npx tsup (it started on old code)")
            init = args.get("init")
            print(f"        started from: {init or 'scratch'}   entropy coef: {args.get('ent')}")
            if init and not Path(ROOT / init).exists() and not Path(init).exists():
                say(WARN, f"init checkpoint {init} no longer exists")
        log = d / "log.jsonl"
        if log.exists():
            age = time.time() - log.stat().st_mtime
            last = json.loads(log.read_text().strip().splitlines()[-1])
            say(OK if age < 120 else BAD, f"log updated {age:.0f}s ago: update {last.get('update')}, {last.get('steps', 0) / 1e6:.1f}M steps, "
                f"{last.get('sps')} steps/s", "training may be stuck or dead; check its window")
            if last.get("sps") and last["sps"] < 8000:
                say(WARN, f"speed {last['sps']} steps/s is low (expect ~12-14k with 20 workers)", "look for other processes using the CPU")
            print(f"        mean bot skill now {last.get('bot_skill')}")
            pr = next((json.loads(l).get("practice_by_tank") for l in reversed(log.read_text().strip().splitlines()) if '"practice_by_tank"' in l), None)
            if pr is not None:
                print(f"        finishing practice on for classes: {sorted(int(t) for t in pr) or 'none'}")
        ck = d / "latest.pt"
        if ck.exists():
            try:
                import torch
                c = torch.load(ck, map_location="cpu", weights_only=False)
                say(OK if c.get("obs_version", 1) >= 2 else BAD, f"latest.pt is obs version {c.get('obs_version', 1)}", "restart training on the new code")
                say(OK if c.get("pool_fix") else BAD, "network has the empty-set pooling fix" if c.get("pool_fix") else
                    "network was trained with the pooling bug", "start a fresh run (no --init) on the new code")
            except Exception as e:
                say(WARN, f"couldn't read latest.pt: {e}")
        else:
            print("        no checkpoint yet (first one after 50 updates, ~3 min)")
        vl = d / "val.jsonl"
        if vl.exists():
            v = json.loads(vl.read_text().strip().splitlines()[-1])
            print(f"        last validation: update {v.get('update')}, vs Penta full {v.get('val_win')}, vs Penta 50% {v.get('val_win_easy')}")

    # ---- 5. GPU
    print("\n-- gpu")
    try:
        import torch
        n = torch.cuda.device_count()
        say(OK if n >= 1 else BAD, f"torch sees {n} GPU(s)", "pip install torch --index-url https://download.pytorch.org/whl/cu128")
    except Exception as e:
        say(BAD, f"torch not importable: {e}", "source .venv/bin/activate")
    smi = sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader", cwd=None)
    for line in smi.splitlines():
        print("        gpu " + line)

    print(f"\n== {'all good' if problems == 0 else f'{problems} problem(s) to fix'}")


if __name__ == "__main__":
    main()
