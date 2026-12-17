/*
    diep-rl live mode. Licensed AGPL-3.0 like the rest of diepcustom.

    Runs the normal diepcustom server (web client + websocket on PORT, default 8080) and adds an
    agent port (AGENT_PORT, default 8091) where trained policies control tanks in the live games.

    Agent protocol (TCP). Client -> server frames: u32 length (LE, type byte + payload) | u8 type | payload
      1 JOIN    UTF-8 JSON { gamemode?: "ffa", name?, level?: 45, path?: number[], build?: string, priority?: string[], x?, y? }
      3 ACTION  int32[3] = move 0..8, aim 0..n_aim-1, fire 0/1   (held until the next ACTION)
    Server -> client, every tick while joined: u32 length | u8 alive | u32 tick | f32[OBS_DIM] observation
    After a frame with alive = 0 the tank is gone; send JOIN again to respawn.
*/

import * as net from "net";
import "../index"; // starts the regular server (games are created once it is listening)
import GameServer from "../Game";
import { HeadlessPlayer } from "./Player";
import { OBS_DIM, maskedClassIds, snapshotWorld, writeObservation } from "./Observation";
import { StatName, parseBuild, statByName, upgradePathTo, defaultBuildFor, defaultPriorityFor } from "./Tanks";
import { BotBrain } from "./Bots";
import { AIM_OFFSETS_DEG, aimAngle, nearestEnemyAngle } from "./Aim";
import { ArenaFlags } from "../Const/Enums";

const AGENT_PORT = parseInt(process.env.AGENT_PORT || "8091");
const AGENT_HOST = process.env.AGENT_HOST || "127.0.0.1";
const N_AIM = parseInt(process.env.N_AIM || "24");

interface JoinRequest {
    gamemode?: string;
    /** Spawn next to the first browser player (offset in units), instead of x/y or a random spot. */
    near?: number;
    name?: string;
    level?: number;
    path?: number[];
    build?: string;
    priority?: StatName[];
    /** Optional fixed spawn point (otherwise a random one, like a normal player). */
    x?: number;
    y?: number;
    /** Run one of the training bots instead of taking actions from the socket (for playtesting against them). */
    bot?: { tank: number; skill?: number; build?: string; respawn?: boolean };
    /** The checkpoint was trained with target-relative aim (Aim.ts): aim actions are offsets from the nearest enemy. */
    aim_relative?: boolean;
    /** Classes the agent never trained against: hide their identity, as in training (only the descriptor shows). */
    mask_class_ids?: number[];
}

// CHEATS=1: let browser players use the dev keys in every gamemode (e.g. K = level up), for playtesting.
if (process.env.CHEATS === "1") {
    const enable = (): void => {
        if (!GameServer.games.length) { setTimeout(enable, 500); return; }
        for (const g of GameServer.games) g.arena.arenaData.flags |= ArenaFlags.canUseCheats;
        console.log("[agent] cheats enabled for browser players (K = level up)");
    };
    enable();
}

const MOVE_DIRS: [number, number][] = [[0, 0]];
for (let k = 0; k < 8; ++k) MOVE_DIRS.push([Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]);

class AgentSession {
    private player: HeadlessPlayer | null = null;
    private game: GameServer | null = null;
    private pendingJoin: JoinRequest | null = null;
    private lastJoin: JoinRequest | null = null;
    private action = { move: 0, aim: 0, fire: 0 };
    /** World angle of the current aim action, fixed when the action arrives (as in training). */
    private aimAng = 0;
    private obs = new Float32Array(OBS_DIM);
    private wasAlive = false;
    private brain: BotBrain | null = null;
    private respawnAt = -1;
    private readonly pre = () => this.preEntity();
    private readonly post = () => this.postTick();

    public constructor(private sock: net.Socket) {}

    public join(req: JoinRequest) {
        this.detach();
        const mode = req.gamemode ?? "ffa";
        const game = GameServer.games.find(g => g.gamemode === mode);
        if (!game) throw new Error(`no game "${mode}" (have: ${GameServer.games.map(g => g.gamemode).join(", ")})`);
        this.game = game;
        this.pendingJoin = req;
        game.preEntityHooks.push(this.pre);
        game.postTickHooks.push(this.post);
        console.log(`[agent] ${req.name ?? "agent"} joining ${mode}`);
    }

    public setAction(move: number, aim: number, fire: number) {
        this.action.move = Math.max(0, Math.min(8, move | 0));
        const rel = !!this.lastJoin?.aim_relative;
        const n = rel ? AIM_OFFSETS_DEG.length : N_AIM;
        this.action.aim = ((aim | 0) % n + n) % n;
        this.action.fire = Math.max(0, Math.min(3, fire | 0));   // bit mask: 1 left click, 2 right click
        const p = this.player, game = this.game;
        const base = rel && p && p.isAlive() && game ? nearestEnemyAngle(snapshotWorld(game), p) : null;
        this.aimAng = aimAngle(rel, this.action.aim, n, base, this.aimAng);
    }

    private preEntity() {
        const game = this.game!;
        if (this.pendingJoin) {
            if (!game.arena.isOpen()) return; // wait out the lobby countdown
            const req = this.pendingJoin;
            this.pendingJoin = null;
            this.lastJoin = req;
            for (const t of req.mask_class_ids ?? []) maskedClassIds.add(t);
            if (req.bot) {
                const tank = req.bot.tank;
                req.path = upgradePathTo(tank);
                req.build = req.bot.build ?? defaultBuildFor(tank);
                (req as any)._priority = defaultPriorityFor(tank);
                this.brain = BotBrain.random(tank, req.bot.skill ?? 1);
            }
            // Spawn here: the collision grid is unlocked between preTick and the entity tick.
            let pos: { x: number, y: number } | null = null;
            if (typeof req.near === "number") {
                for (const client of game.clients) {
                    const t = client.camera?.cameraData.values.player as any;
                    if (t && t.positionData) {
                        const a = Math.random() * Math.PI * 2;
                        pos = { x: t.positionData.values.x + Math.cos(a) * req.near, y: t.positionData.values.y + Math.sin(a) * req.near };
                        break;
                    }
                }
                if (!pos) { this.pendingJoin = req; return; } // no browser player spawned yet: keep waiting
            }
            const { x, y } = pos ?? ((typeof req.x === "number" && typeof req.y === "number") ? { x: req.x, y: req.y } : game.arena.findPlayerSpawnLocation());
            this.player = new HeadlessPlayer(game);
            this.player.spawn({
                level: req.level ?? 45,
                path: req.path ?? [8, 9, 23],
                build: parseBuild(req.build ?? "5/7/7/0/0/0/7/7"),
                priority: (req as any)._priority ?? (req.priority ?? ["body", "maxhp", "move", "reload", "regen"]).map(statByName),
                x, y, name: req.name ?? "agent",
            });
            this.action = { move: 0, aim: 0, fire: 0 };
            if (this.player.tank) game.agentTanks.add(this.player.tank);
            console.log(`[agent] ${req.name ?? "agent"} spawned at (${Math.round(x)}, ${Math.round(y)})`);
        }
        if (this.respawnAt >= 0 && game.tick >= this.respawnAt && this.lastJoin) {
            this.respawnAt = -1;
            this.pendingJoin = this.lastJoin;
        }
        const p = this.player;
        if (!p || !p.isAlive()) return;
        if (this.brain) {
            const d = this.brain.decide(game, snapshotWorld(game), p, 1);
            p.applyInputs(d.mx, d.my, d.aimX, d.aimY, d.fire);
            return;
        }
        const t = p.tank!;
        const ang = this.aimAng;
        const [mx, my] = MOVE_DIRS[this.action.move];
        p.applyInputs(mx, my, t.positionData.values.x + Math.cos(ang) * 400, t.positionData.values.y + Math.sin(ang) * 400, this.action.fire);
    }

    private postTick() {
        const p = this.player, game = this.game!;
        if (!p) return;
        p.progress();
        const alive = p.isAlive();
        writeObservation(game, snapshotWorld(game), p, { posSigma: 0, dropProb: 0 }, {
            lastMove: this.action.move,
            lastAimCos: Math.cos(this.aimAng),
            lastAimSin: Math.sin(this.aimAng),
            lastFire: this.action.fire | 0,
            timeLeftFrac: 1, // no time limit live; training episodes start at 1
        }, this.obs, 0);
        const body = Buffer.allocUnsafe(1 + 4 + OBS_DIM * 4);
        body.writeUInt8(alive ? 1 : 0, 0);
        body.writeUInt32LE(game.tick >>> 0, 1);
        Buffer.from(this.obs.buffer).copy(body, 5);
        const head = Buffer.allocUnsafe(4);
        head.writeUInt32LE(body.length, 0);
        if (!this.sock.destroyed) this.sock.write(Buffer.concat([head, body]));
        if (!alive && this.wasAlive) {
            console.log(`[agent] ${p.tank?.nameData.values.name ?? "agent"} died`);
            if (p.tank) game.agentTanks.delete(p.tank);
            this.player = null;
            if (this.brain && this.lastJoin?.bot?.respawn) {
                this.respawnAt = game.tick + 75; // 3 s, then spawn again (near the player if --near)
                this.wasAlive = false;
                return;
            }
            this.detach();
        }
        this.wasAlive = alive;
    }

    public detach() {
        if (this.game) {
            const g = this.game;
            g.preEntityHooks = g.preEntityHooks.filter(h => h !== this.pre);
            g.postTickHooks = g.postTickHooks.filter(h => h !== this.post);
        }
        if (this.player?.tank) this.game?.agentTanks.delete(this.player.tank);
        if (this.player?.tank && this.player.isAlive()) this.player.tank.destroy();
        this.player = null;
        this.wasAlive = false;
    }
}

const server = net.createServer(sock => {
    sock.setNoDelay(true);
    const session = new AgentSession(sock);
    let buf = Buffer.alloc(0);
    sock.on("data", (chunk: Buffer) => {
        buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
        while (buf.length >= 4) {
            const len = buf.readUInt32LE(0);
            if (buf.length < 4 + len) break;
            const type = buf[4];
            const payload = buf.subarray(5, 4 + len);
            buf = buf.subarray(4 + len);
            try {
                if (type === 1) session.join(JSON.parse(payload.toString("utf8")));
                else if (type === 3) session.setAction(payload.readInt32LE(0), payload.readInt32LE(4), payload.readInt32LE(8));
            } catch (e) {
                console.log("[agent] bad message:", (e as Error).message);
            }
        }
    });
    const bye = () => session.detach();
    sock.on("close", bye);
    sock.on("error", bye);
});
server.listen(AGENT_PORT, AGENT_HOST, () => console.log(`[agent] agent port listening on ${AGENT_HOST}:${AGENT_PORT}`));
