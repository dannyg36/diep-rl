"""Vectorised env over headless diepcustom Node workers (one process per worker, stdin/stdout binary protocol)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parent.parent / "sim"
WORKER_JS = SIM_DIR / "lib" / "Headless" / "main.js"

INIT, RESET, STEP, CLOSE, BENCH, SETCFG, RENDER = 1, 2, 3, 4, 5, 6, 7


class _Worker:
    def __init__(self, cfg: dict, cpu: int | None = None):
        if not WORKER_JS.exists():
            raise FileNotFoundError(f"{WORKER_JS} missing: run `npm install && npx tsup` in {SIM_DIR}")
        cmd = ["node", str(WORKER_JS)]
        if cpu is not None and os.path.exists("/usr/bin/taskset"):
            cmd = ["taskset", "-c", str(cpu)] + cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env={**os.environ, "DIEP_HEADLESS": "1"}, cwd=SIM_DIR)
        self.send(INIT, json.dumps(cfg).encode())
        self.spec = json.loads(self.recv())

    def send(self, kind: int, payload: bytes = b""):
        self.proc.stdin.write(struct.pack("<IB", len(payload) + 1, kind) + payload)
        self.proc.stdin.flush()

    def recv(self) -> bytes:
        head = self.proc.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError(f"worker exited (code {self.proc.poll()}); see stderr above")
        (n,) = struct.unpack("<I", head)
        return self.proc.stdout.read(n)

    def close(self):
        try:
            self.send(CLOSE)
        except Exception:
            pass
        self.proc.wait(timeout=5)


class DiepVecEnv:
    """All slots of all workers, flattened: index = worker * slots_per_worker + game * slots_per_game + slot."""

    def __init__(self, num_workers: int, cfg: dict, seed: int = 0, pin_cpus: bool = False):
        self.workers = [_Worker({**cfg, "seed": seed * 10007 + i + 1}, cpu=i if pin_cpus else None)
                        for i in range(num_workers)]
        spec = self.workers[0].spec
        self.spec = spec
        self.obs_dim = spec["obs_dim"]
        self.info_dim = spec["info_dim"]
        self.slots_per_worker = spec["num_slots"]
        self.slots_per_game = spec["slots_per_game"]
        self.learner_slots = spec["learner_slots"]
        self.n_move, self.n_aim = spec["n_move"], spec["n_aim"]
        self.n_fire = spec.get("n_fire", 2)   # 2 = off/on; 4 = off/left/right/both (Dual Barrel)
        self.num_slots = num_workers * self.slots_per_worker
        self.is_learner = (np.arange(self.num_slots) % self.slots_per_game) < self.learner_slots

    def _parse(self, frame: bytes):
        n, d, i = self.slots_per_worker, self.obs_dim, self.info_dim
        o = 0
        obs = np.frombuffer(frame, np.float32, n * d, o).reshape(n, d); o += n * d * 4
        rew = np.frombuffer(frame, np.float32, n, o); o += n * 4
        info = np.frombuffer(frame, np.float32, n * i, o).reshape(n, i); o += n * i * 4
        done = np.frombuffer(frame, np.uint8, n, o); o += n
        ctrl = np.frombuffer(frame, np.uint8, n, o)
        return obs, rew, info, done, ctrl

    def _gather(self):
        parts = [self._parse(w.recv()) for w in self.workers]
        return tuple(np.concatenate([p[k] for p in parts]) for k in range(5))

    def reset(self):
        for w in self.workers:
            w.send(RESET)
        obs, _, _, _, ctrl = self._gather()
        return obs, ctrl

    def step(self, actions: np.ndarray):
        """actions: int32 [num_slots, 3]. Returns obs, reward, info, done, controller (0 policy / 1 scripted)."""
        actions = np.ascontiguousarray(actions, dtype=np.int32).reshape(len(self.workers), -1)
        for w, a in zip(self.workers, actions):
            w.send(STEP, a.tobytes())  # all workers step in parallel
        return self._gather()

    def set_config(self, patch: dict):
        """Change env settings for episodes that start from now on (e.g. curriculum)."""
        for w in self.workers:
            w.send(SETCFG, json.dumps(patch).encode())
        for w in self.workers:
            w.recv()

    def render_state(self, worker: int = 0, game: int = 0, final: bool = False) -> dict:
        """World state of one game, for drawing videos. final=True: the last frame of the game that just ended
        (needs keep_final_render in the config)."""
        w = self.workers[worker]
        w.send(RENDER, json.dumps({"game": game, "final": final}).encode())
        return json.loads(w.recv())

    def benchmark(self, steps: int = 500):
        for w in self.workers:
            w.send(BENCH, json.dumps({"steps": steps}).encode())
        return [json.loads(w.recv()) for w in self.workers]

    def close(self):
        for w in self.workers:
            w.close()
