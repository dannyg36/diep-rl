/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    Binary request/response protocol over stdin/stdout (one worker process per Python env worker).

    Request:  u32 length (LE, counts the type byte + payload) | u8 type | payload
      1 INIT   payload = UTF-8 JSON EnvConfig     -> reply: UTF-8 JSON spec
      2 RESET  no payload                          -> reply: step frame
      3 STEP   payload = int32[numSlots*3]         -> reply: step frame
      4 CLOSE  no payload                          -> process exits
      5 BENCH  payload = UTF-8 JSON {steps}        -> reply: UTF-8 JSON timing (random actions)
      6 SETCFG payload = UTF-8 JSON partial config -> reply: "ok" (applies to new episodes)
      7 RENDER payload = UTF-8 JSON {game}         -> reply: UTF-8 JSON world state of that game (videos)
    Reply: u32 length | payload
    Step frame: obs f32[N*OBS_DIM] | reward f32[N] | info f32[N*INFO_DIM] | done u8[N] | controller u8[N]
*/

import { format } from "util";

// stdout carries the binary protocol: route every engine log line to stderr.
const toStderr = (...args: any[]) => { process.stderr.write(format(...args) + "\n"); };
console.log = toStderr; console.info = toStderr; console.warn = toStderr; console.debug = toStderr;

import { HeadlessEnv, INFO_DIM } from "./Env";
import { AIM_OFFSETS_DEG } from "./Aim";
import { OBS_DIM, OBS_LAYOUT } from "./Observation";
import { NUM_TANK_IDS } from "./Tanks";
import { External } from "./External";
import { pathToFileURL } from "url";

// A real dynamic import (the bundler would turn import() into require()).
const importModule = new Function("u", "return import(u)") as (u: string) => Promise<any>;

/** Seeded Math.random (mulberry32) so a worker's run is reproducible from its seed. */
function seedRandom(seed: number) {
    let a = (seed >>> 0) || 0x9e3779b9;
    Math.random = () => {
        a = (a + 0x6D2B79F5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

let env: HeadlessEnv | null = null;

function reply(payload: Buffer) {
    const header = Buffer.allocUnsafe(4);
    header.writeUInt32LE(payload.length, 0);
    process.stdout.write(header);
    process.stdout.write(payload);
}

function stepFrame(e: HeadlessEnv): Buffer {
    return Buffer.concat([
        Buffer.from(e.obs.buffer, e.obs.byteOffset, e.obs.byteLength),
        Buffer.from(e.reward.buffer, e.reward.byteOffset, e.reward.byteLength),
        Buffer.from(e.info.buffer, e.info.byteOffset, e.info.byteLength),
        Buffer.from(e.done.buffer, e.done.byteOffset, e.done.byteLength),
        Buffer.from(e.controller.buffer, e.controller.byteOffset, e.controller.byteLength),
    ]);
}

function handle(type: number, payload: Buffer) {
    switch (type) {
        case 1: {
            const cfg = JSON.parse(payload.toString("utf8"));
            if (cfg.external && !External.create) {
                // Load the outside controller first; Python waits for the INIT reply, so nothing else arrives meanwhile.
                importModule(pathToFileURL(cfg.external.module).href).then(mod => {
                    const make = mod.createAgent;
                    if (typeof make !== "function") throw new Error(cfg.external.module + " has no createAgent export");
                    External.create = (side: number) => make(cfg.external.weights, side);
                    handle(type, payload);
                }).catch(err => { console.error(err); process.exit(1); });
                return;
            }
            seedRandom(cfg.seed ?? 0);
            env = new HeadlessEnv(cfg);
            reply(Buffer.from(JSON.stringify({
                obs_dim: OBS_DIM, layout: OBS_LAYOUT, info_dim: INFO_DIM, num_tank_ids: NUM_TANK_IDS,
                num_slots: env.numSlots, slots_per_game: env.cfg.slots_per_game, learner_slots: env.cfg.learner_slots,
                n_move: 9, n_aim: env.cfg.n_aim, n_fire: env.cfg.n_fire ?? 2, config: env.cfg,
                aim_offsets_deg: env.cfg.aim_relative ? AIM_OFFSETS_DEG : null,
            }), "utf8"));
            return;
        }
        case 2:
            if (!env) throw new Error("RESET before INIT");
            env.resetAll();
            reply(stepFrame(env));
            return;
        case 3: {
            if (!env) throw new Error("STEP before INIT");
            const n = env.numSlots * 3;
            if (payload.length !== n * 4) throw new Error(`STEP payload ${payload.length} bytes, expected ${n * 4}`);
            const actions = new Int32Array(n);
            for (let i = 0; i < n; ++i) actions[i] = payload.readInt32LE(i * 4);
            env.step(actions);
            reply(stepFrame(env));
            return;
        }
        case 4:
            process.exit(0);
        case 5: {
            if (!env) throw new Error("BENCH before INIT");
            const { steps } = JSON.parse(payload.toString("utf8"));
            const n = env.numSlots * 3;
            const actions = new Int32Array(n);
            env.resetAll();
            const t0 = process.hrtime.bigint();
            let dones = 0;
            for (let k = 0; k < steps; ++k) {
                for (let i = 0; i < env.numSlots; ++i) {
                    actions[i * 3] = Math.floor(Math.random() * 9);
                    actions[i * 3 + 1] = Math.floor(Math.random() * env.cfg.n_aim);
                    actions[i * 3 + 2] = Math.random() < 0.7 ? 1 : 0;
                }
                env.step(actions);
                for (let i = 0; i < env.numSlots; ++i) dones += env.done[i];
            }
            const sec = Number(process.hrtime.bigint() - t0) / 1e9;
            reply(Buffer.from(JSON.stringify({
                seconds: sec, steps, slots: env.numSlots, games: env.cfg.num_games,
                ticks_per_sec: steps * env.cfg.frame_skip * env.cfg.num_games / sec,
                slot_steps_per_sec: steps * env.numSlots / sec, episodes_finished: dones,
            }), "utf8"));
            return;
        }
        case 6:
            if (!env) throw new Error("SETCFG before INIT");
            env.updateConfig(JSON.parse(payload.toString("utf8")));
            reply(Buffer.from("ok"));
            return;
        case 7:
            if (!env) throw new Error("RENDER before INIT");
            const req = JSON.parse(payload.toString("utf8"));
            const g = req.game ?? 0;
            reply(Buffer.from(JSON.stringify(req.final ? (env.finalRender[g] ?? null) : env.renderState(g))));
            return;
        default:
            throw new Error("Unknown message type " + type);
    }
}

let buf = Buffer.alloc(0);
process.stdin.on("data", (chunk: Buffer) => {
    buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
    while (buf.length >= 4) {
        const len = buf.readUInt32LE(0);
        if (buf.length < 4 + len) break;
        const type = buf[4];
        const payload = buf.subarray(5, 4 + len);
        buf = buf.subarray(4 + len);
        handle(type, Buffer.from(payload));
    }
});
process.stdin.on("end", () => process.exit(0));
process.on("uncaughtException", (err) => {
    process.stderr.write("[diep-rl worker] " + (err.stack || String(err)) + "\n");
    process.exit(1);
});
