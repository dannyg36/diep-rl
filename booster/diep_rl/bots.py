"""Spawn the training bots on the live server, to play against them yourself.

    cd sim && CHEATS=1 npm run serve                         # server, with K = level up for browser players
    python -m diep_rl.bots Triplet Octo --skill 0.5 --near 900 --respawn

Each name becomes one bot, using the same brain, build and upgrade path as in training (level 45).
They spawn --near units from the first browser player (after the arena countdown) and, with --respawn,
come back 3 s after dying. Ctrl-C removes them.
"""
import argparse
import json
import socket
import struct
import threading
import time

from .evaluate import TANK_NAMES
from .record import _tank_id


def _send(sock, kind, payload):
    sock.sendall(struct.pack("<IB", len(payload) + 1, kind) + payload)


def _drain(sock):
    try:
        while sock.recv(1 << 16):
            pass
    except OSError:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tanks", nargs="+", help="bot classes, e.g. Triplet Octo Penta Spike (repeat a name for two of it)")
    p.add_argument("--skill", type=float, default=1.0, help="0..1, like training (1 = full strength)")
    p.add_argument("--build", default=None, help='override stats, e.g. "0/2/3/7/7/7/7/0" or "0/0/0/5/7/7/7/7" (regen/hp/body/bspd/pen/dmg/reload/move)')
    p.add_argument("--near", type=float, default=900, help="spawn this far from the first browser player (0 = random spot)")
    p.add_argument("--respawn", action="store_true", help="respawn 3 s after dying")
    p.add_argument("--gamemode", default="ffa")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8091)
    a = p.parse_args()

    socks = []
    for i, name in enumerate(a.tanks):
        tid = _tank_id(name)
        bot = {"tank": tid, "skill": a.skill, "respawn": a.respawn}
        if a.build:
            bot["build"] = a.build
        join = {"gamemode": a.gamemode, "name": f"{TANK_NAMES.get(tid, name)} bot", "level": 45, "bot": bot}
        if a.near > 0:
            join["near"] = a.near
        s = socket.create_connection((a.host, a.port))
        _send(s, 1, json.dumps(join).encode())
        threading.Thread(target=_drain, args=(s,), daemon=True).start()  # server streams observations; ignore them
        socks.append(s)
        print(f"spawning {TANK_NAMES.get(tid, name)} (skill {a.skill:.0%}){' with respawn' if a.respawn else ''}")
    print("bots appear after the arena countdown, next to you once you have spawned. Ctrl-C removes them.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for s in socks:
            s.close()
        print("bots removed")


if __name__ == "__main__":
    main()
