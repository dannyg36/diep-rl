"""Run a trained checkpoint on a live diepcustom server started with `npm run serve` (in danny/sim).

    python -m diep_rl.play runs/duel1/latest.pt --name danny
    python -m diep_rl.play runs/duel1/latest.pt --host 1.2.3.4 --respawn

The policy acts every `frame_skip` ticks (2 = 12.5 Hz, same as training) and its action is held in between.
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import time

import numpy as np
import torch

from .evaluate import load
from .configs import HOLDOUT_TANKS


def recv_exact(sock, n):
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("server closed the connection")
        out += chunk
    return bytes(out)


def send(sock, kind, payload=b""):
    sock.sendall(struct.pack("<IB", len(payload) + 1, kind) + payload)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--gamemode", default="ffa")
    p.add_argument("--name", default="danny")
    p.add_argument("--level", type=int, default=45)
    p.add_argument("--spawn", type=float, nargs=2, metavar=("X", "Y"), help="fixed spawn point (map centre is 0 0)")
    p.add_argument("--near", type=float, default=None, metavar="DIST",
                   help="spawn DIST units from the first browser player (waits until one has spawned)")
    p.add_argument("--respawn", action="store_true", help="rejoin automatically after dying")
    p.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    dev = torch.device(a.device)
    model, ck = load(a.ckpt, dev)
    env = ck["env"]
    frame_skip = env.get("frame_skip", 2)
    obs_dim = sum([ck["layout"]["self"]] + [k * f for k, f in (ck["layout"]["tanks"], ck["layout"]["proj"], ck["layout"]["shapes"])])
    join = {"gamemode": a.gamemode, "name": a.name, "level": a.level, "path": env["agent_path"],
            "build": env["agent_build"], "priority": env["agent_priority"], "mask_class_ids": env.get("mask_class_ids", HOLDOUT_TANKS),
            "aim_relative": bool(env.get("aim_relative"))}
    if a.spawn:
        join.update(x=a.spawn[0], y=a.spawn[1])
    if a.near is not None:
        join["near"] = a.near

    sock = socket.create_connection((a.host, a.port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send(sock, 1, json.dumps(join).encode())
    print(f"joined {a.gamemode} as {a.name!r} (Dual Barrel build {env['agent_build']})")

    ticks, lives, last_print, seen_alive = 0, 1, time.time(), False
    while True:
        (n,) = struct.unpack("<I", recv_exact(sock, 4))
        body = recv_exact(sock, n)
        alive, tick = body[0], struct.unpack_from("<I", body, 1)[0]
        if not alive:
            if seen_alive:
                print(f"died at tick {tick}")
                if not a.respawn:
                    return
                lives += 1
                seen_alive = False
                send(sock, 1, json.dumps(join).encode())
            continue
        seen_alive = True
        ticks += 1
        if ticks % frame_skip:
            continue
        obs = torch.from_numpy(np.frombuffer(body, np.float32, obs_dim, 5).copy()).to(dev).unsqueeze(0)
        with torch.no_grad():
            act = model.act(obs, deterministic=not a.sample, with_value=False)[0][0].cpu().numpy().astype(np.int32)
        send(sock, 3, act.tobytes())
        if time.time() - last_print > 5:
            last_print = time.time()
            print(f"tick {tick}  life {lives}  hp {obs[0, 0].item():.0%}  enemies in view {obs[0, 18].item() * 8:.0f}")


if __name__ == "__main__":
    main()
