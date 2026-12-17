/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    A batch of headless games stepped in lockstep. Each game has `slots_per_game` player slots;
    slots [0, learner_slots) are always policy-controlled (the learner), the rest are opponents
    that are either scripted bots or policy snapshots (chosen per episode with p_scripted).
*/

import TankBody from "../Entity/Tank/TankBody";
import GameServer from "../Game";
import ArenaEntity, { ArenaState } from "../Native/Arena";
import ShapeManager from "../Misc/ShapeManager";
import { PHYSICS_KEYS, PhysicsParams, defaultPhysicsParams } from "../Physics/Params";
import { Stat } from "../Const/Enums";
import { HeadlessPlayer } from "./Player";
import { BotBrain } from "./Bots";
import { External, ExternalAgent, captureFor, toInputs } from "./External";
import {
    DEFAULT_OPPONENT_TANKS, StatName, defaultBuildFor, defaultPriorityFor, parseBuild, statByName,
    tanksAvailableAt, upgradePathTo,
} from "./Tanks";
import { OBS_DIM, ObsNoise, WorldSnapshot, maskedClassIds, snapshotWorld, writeObservation } from "./Observation";
import { ShotHooks } from "./ShotHooks";
import Drone from "../Entity/Tank/Projectile/Drone";
import { AIM_OFFSETS_DEG, aimAngle, nearestEnemyAngle } from "./Aim";
import Trap from "../Entity/Tank/Projectile/Trap";

export interface RewardConfig {
    win: number;
    loss: number;
    draw: number;
    damage_dealt: number;
    damage_taken: number;
    score: number;
    kill: number;
    death: number;
    /** Duel: potential-based shaping on distance to the opponent (reward per 1000 units closed, capped at 4000). */
    approach: number;
    /** Duel: per decision step while boosting (fire) and aimed within ~60 degrees of an on-screen opponent,
     *  times how well aimed (cos). Teaches a Booster to thrust at the enemy instead of drifting. */
    aim_boost: number;
    /** Duel: if > 0, the approach shaping only pulls the agent in until it is within this many units
     *  (Phi = -approach * max(0, dist - range_far)/1000), so it closes to firing range but is not paid to touch. */
    range_far?: number;
    /** Duel: cost per second for every 1000 units the agent is beyond range_far while both are alive
     *  (not potential-based: it makes staying far away worse, not just getting there). */
    range_cost?: number;
    /** Don't charge range_cost against scripted rammers: they come to the agent, and keeping away is the counter. */
    range_cost_skip_ram?: boolean;
    /** Duel: against a scripted rammer, cost per second for every 100 units it is closer than ram_near
     *  (centre to centre). A steady push to keep away well before contact, instead of one lump at contact. */
    ram_near_cost?: number;
    ram_near?: number;
    /** Duel: reward per dodged shot. A dodge = an enemy bullet (not a drone or trap) that, at the agent's current
     *  motion, would have hit within dodge_ticks, then went past without touching it, while the agent took no bullet
     *  damage in between. Shots that disappear (shot down, hit a shape, expired) earn nothing. */
    dodge?: number;
    /** Most dodge reward one game can pay (stops it farming near-misses). */
    dodge_cap?: number;
    /** Only shots this close in time count as threats (ticks). */
    dodge_ticks?: number;
    /** Duel: extra penalty per fraction of its own max HP lost to body collisions (on top of damage_taken). */
    collision?: number;
    /** Duel: at a timeout, also charge this weight x the HP it still has, as if it had died (1.0 with
     *  damage_taken 1.0 makes a draw score exactly like dying, so running out the clock never pays). */
    draw_hp?: number;
    /** Duel: score HP changes net of healing (opponent regen takes back damage reward, its own regen gives back
     *  damage penalty). Over a game the damage terms then equal start-to-end HP lost, so chip-and-regen can't be farmed. */
    hp_net?: boolean;
    /** Duel: at a timeout against a scripted rammer (ram_tank_ids), also charge `collision` x the HP it still has, i.e.
     *  score the timeout exactly as if the rammer had rammed that remaining HP away: same total as dying to the rammer. */
    draw_vs_ram_hp?: boolean;
}

export interface EnvConfig {
    mode: "duel" | "ffa";
    num_games: number;
    slots_per_game: number;
    learner_slots: number;
    frame_skip: number;
    max_game_ticks: number;
    n_aim: number;
    /** Aim actions are offsets from the nearest enemy tank on screen (Aim.ts) instead of absolute directions.
     *  Forces n_aim to AIM_OFFSETS_DEG.length. */
    aim_relative?: boolean;
    /** Fire choices for the policy: 2 = off / on (left click), 4 = off / left / right / both (Dual Barrel). */
    n_fire?: number;
    p_scripted: number;
    agent_path: number[];
    agent_build: string;
    agent_priority: StatName[];
    start_level: [number, number];
    opponent_start_level: [number, number];
    arena_size: [number, number];
    shapes: [number, number];
    spawn_dist: [number, number];
    /** Duel, training only: [share, min, max]. That share of games starts the two tanks min..max apart instead of spawn_dist. */
    close_start?: [number, number, number];
    /** Duel, training only: replaces close_start against scripted rammers (ram_tank_ids), and no rammer starts closer
     *  than its min. Rammers need a few volleys of warning; point-blank starts against them taught little. */
    close_start_ram?: [number, number, number];
    opponent_tanks: number[];
    /** Evaluation only: an outside controller plays the opponent (see External.ts). build is in display
     *  order (regen/maxhp/body/bspeed/pen/dmg/reload/move); module/weights are read by the worker. */
    /** An external (JavaScript) bot, e.g. the rival's. frac: share of scripted opponents it replaces (default 1 = all);
     *  hp: its starting HP fraction (default 1). Its games report opponent id RIVAL_ID. */
    external?: { module: string; weights: any; tank: number; build: string; name?: string; frac?: number; hp?: number };
    /** Share of gun/sniper/trap/drone bots that get the fast glass-cannon build instead of their usual one. */
    fast_build_frac?: number;
    /** Per-class override of fast_build_frac (class id -> share), e.g. to play weak slow-build matchups more often. */
    fast_build_by_tank?: Record<string, number>;
    /** Videos / evaluation: force every scripted bot's style and/or drone screening instead of picking at random. */
    bot_style?: "aggressive" | "balanced" | "passive";
    bot_screens?: boolean;
    /** Scripted-bot skill, sampled per bot from this range (see BotBrain.random). */
    bot_skill: [number, number];
    /** Per-class override of the top of the skill range (curriculum per opponent class); range is [hi - 0.3, hi]. */
    bot_skill_by_tank?: Record<string, number>;
    /** Duel: relative sampling weight per opponent class (missing = 1). Set by the trainer to favour classes it loses to. */
    opponent_weights?: Record<string, number>;
    /** Classes whose one-hot identity is hidden from every observation (held-out opponents). */
    mask_class_ids?: number[];
    /** Duel "finishing practice": per opponent class, chance a game starts that (scripted) bot at reduced HP. */
    handicap_by_tank?: Record<string, number>;
    /** HP fraction range for finishing-practice starts. */
    handicap_hp?: [number, number];
    /** Duel: scripted opponent classes that count as rammers for `reward.draw_vs_ram_hp`. */
    ram_tank_ids?: number[];
    /** Chance, per observation, that an enemy's class one-hot is hidden (descriptor still shown). Training only. */
    class_dropout?: number;
    dr_scale: number;
    dr_ranges: Partial<Record<keyof PhysicsParams, number>>;
    latency_ticks: [number, number];
    obs_noise: number;
    obs_drop: number;
    reward: RewardConfig;
    seed: number;
}

export const DEFAULT_CONFIG: EnvConfig = {
    mode: "duel",
    num_games: 4,
    slots_per_game: 2,
    learner_slots: 1,
    frame_skip: 2,
    max_game_ticks: 25 * 90,
    n_aim: 24,
    p_scripted: 0.5,
    agent_path: [8, 9, 23], // Flank Guard -> Tri-Angle -> Booster
    agent_build: "5/7/7/0/0/0/7/7",
    agent_priority: ["body", "maxhp", "move", "reload", "regen"],
    start_level: [45, 45],
    opponent_start_level: [45, 45],
    arena_size: [2500, 5000],
    shapes: [0, 25],
    spawn_dist: [900, 2000],
    opponent_tanks: DEFAULT_OPPONENT_TANKS,
    bot_skill: [1, 1],
    dr_scale: 1.0,
    dr_ranges: {
        friction: 0.10, moveSpeed: 0.10, recoil: 0.15, bulletSpeed: 0.10, bulletDamage: 0.10,
        bulletHealth: 0.10, bulletLife: 0.10, bodyDamage: 0.10, reload: 0.10, knockback: 0.15, regen: 0.20,
    },
    latency_ticks: [0, 4],
    obs_noise: 8,
    obs_drop: 0.03,
    reward: { win: 1, loss: -1, draw: 0, damage_dealt: 0.5, damage_taken: 0.5, score: 0.5, kill: 0.5, death: -1, approach: 0, aim_boost: 0 },
    seed: 0,
};

/** Per-slot info written each step; meaningful on the step where done=1. */
// outcome, score, level, kills, opponent tank id, episode ticks,
// body contacts, contacts it initiated, ram damage dealt (duel), ram damage taken  (damage in HP),
// [10] current opponent tank id, filled EVERY step (for the episode the returned observation belongs to),
// [11] bullet damage dealt (duel), [12] bullet damage taken  (HP), [13] finishing-practice start HP of the opponent (0 = normal)
/** Distance bands for the shot counter: <500, 500-700, 700-900, 900-1200, 1200+. Info columns 14..23 = [fired, hit] per band. */
export const SHOT_BINS = [500, 700, 900, 1200];
/** [24] opponent bot's style: 0 = not a scripted shooter (rammer, past self, external), 1 aggressive, 2 balanced, 3 passive.
 *  [25] drone-class bot: 0 = not a drone-class bot, 1 = strafes as usual, 2 = hides behind its drones. */
export const INFO_DIM = 27;
/** Opponent id reported in info for games against the external (rival) bot. */
export const RIVAL_ID = 100;

export const enum Controller { Policy = 0, Scripted = 1 }

interface QueuedAction {
    at: number;
    mx: number; my: number;
    /** Aim as an angle (policy) or a world point (bots, so drones go where they point). */
    angle: number; aimX: number; aimY: number; world: boolean;
    /** Bots: true = left click. Policy: bit mask, 1 = left click, 2 = right click (see Player.applyInputs). */
    fire: boolean | number;
}

interface Slot {
    player: HeadlessPlayer;
    controller: Controller;
    brain: BotBrain | null;
    /** Outside controller, called every tick (evaluation only). */
    ext: ExternalAgent | null;
    delay: number;
    noise: ObsNoise;
    queue: QueuedAction[];
    cur: QueuedAction | null;
    lastMove: number; lastAimCos: number; lastAimSin: number; lastFire: number;
    epStartTick: number;
    prevHp: number;
    prevOppHp: number;
    prevRam: number;
    prevMaxHp: number;
    prevScore: number;
    prevKills: number;
    oppTank: number;
    /** Scripted bot slots: 1 = its usual (slow) build, 2 = the fast glass-cannon build, 0 = n/a (rammers, agents). */
    build: number;
    /** Front-gun shots this episode by distance band (SHOT_BINS): [fired, hit] pairs. */
    shots: number[];
    /** Enemy shots that were about to hit (dodge reward): shot -> its bullet damage taken when it became a threat. */
    threats: Map<object, number>;
    /** Dodge reward paid so far this game. */
    dodgePaid: number;
}

interface GameInstance {
    game: GameServer;
    slots: Slot[];
    startTick: number;
    /** Duel: last distance between the two tanks (for approach shaping). */
    prevDist: number;
    /** Duel "finishing practice": start the scripted opponent at this HP fraction (0 = normal game). */
    handicap: number;
    handicapApplied: boolean;
    /** Entity snapshot of the game as it stands now (taken once after each step's ticks, reused by the rewards,
     *  the observations and the next step's decisions: nothing moves in between). Unset = take a fresh one. */
    world?: WorldSnapshot;
}

function duelDistance(inst: GameInstance): number {
    const a = inst.slots[0]?.player.tank, b = inst.slots[1]?.player.tank;
    if (!a || !b) return 0;
    return Math.min(4000, Math.hypot(a.positionData.values.x - b.positionData.values.x, a.positionData.values.y - b.positionData.values.y));
}

const randRange = ([lo, hi]: [number, number]) => lo + Math.random() * (hi - lo);
const randInt = ([lo, hi]: [number, number]) => Math.floor(lo + Math.random() * (hi - lo + 1));
const pick = <T>(xs: T[]): T => xs[Math.floor(Math.random() * xs.length)];

const MOVE_DIRS: [number, number][] = [[0, 0]];
for (let k = 0; k < 8; ++k) MOVE_DIRS.push([Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]);

class CountShapeManager extends ShapeManager {
    public count = 0;
    protected get wantedShapes() { return this.count; }
}

function makeArenaClass(size: number, shapes: number): typeof ArenaEntity {
    return class HeadlessArena extends ArenaEntity {
        static override GAMEMODE_ID: string = "headless";
        protected shapes: ShapeManager = (() => { const m = new CountShapeManager(this); m.count = shapes; return m; })();
        public constructor(game: GameServer) {
            super(game);
            this.state = ArenaState.OPEN;
            this.bossManager = null;
            this.updateBounds(size, size);
            game.enableAchievements = false;
        }
    };
}

export class HeadlessEnv {
    public cfg: EnvConfig;
    public games: GameInstance[] = [];
    public readonly numSlots: number;

    // output buffers
    public obs: Float32Array;
    public reward: Float32Array;
    public info: Float32Array;
    public done: Uint8Array;
    public controller: Uint8Array;

    private agentBuild: number[];
    private agentPriority: Stat[];

    public constructor(cfg: Partial<EnvConfig>) {
        this.cfg = { ...DEFAULT_CONFIG, ...cfg, reward: { ...DEFAULT_CONFIG.reward, ...(cfg.reward ?? {}) },
                     dr_ranges: { ...DEFAULT_CONFIG.dr_ranges, ...(cfg.dr_ranges ?? {}) } };
        if (this.cfg.mode === "duel" && this.cfg.slots_per_game !== 2) throw new Error("duel mode needs slots_per_game = 2");
        if (this.cfg.aim_relative) this.cfg.n_aim = AIM_OFFSETS_DEG.length;
        if (this.cfg.learner_slots < 1 || this.cfg.learner_slots > this.cfg.slots_per_game) throw new Error("bad learner_slots");
        this.numSlots = this.cfg.num_games * this.cfg.slots_per_game;
        this.obs = new Float32Array(this.numSlots * OBS_DIM);
        this.reward = new Float32Array(this.numSlots);
        this.info = new Float32Array(this.numSlots * INFO_DIM);
        this.done = new Uint8Array(this.numSlots);
        this.controller = new Uint8Array(this.numSlots);
        this.agentBuild = parseBuild(this.cfg.agent_build);
        this.applyMask();
        this.agentPriority = this.cfg.agent_priority.map(statByName);
        this.installShotHooks();
    }

    /** Everything needed to draw one game (for videos): world coordinates, side 0 = slot 0's team. */
    public renderState(g: number) {
        const inst = this.games[g];
        if (!inst) throw new Error("no game " + g);
        const world = snapshotWorld(inst.game);
        for (const sl of inst.slots) {
            const t = sl.player.tank;
            if (t && !world.tanks.includes(t) && (t as any).positionData) world.tanks.push(t);
        }
        const side = (owner: any) => {
            for (let s = 0; s < inst.slots.length; ++s) if (inst.slots[s].player.tank === owner) return s;
            return -1;
        };
        const r1 = (v: number) => Math.round(v * 10) / 10;
        const tanks = world.tanks.map(t => {
            const s = side(t), a = t.positionData.values.angle;
            return {
                x: r1(t.positionData.values.x), y: r1(t.positionData.values.y), r: r1(t.physicsData.values.size), a: r1(a * 100) / 100,
                side: s, name: t.nameData.values.name, tank: (t as any)._currentTank,
                stats: Array.from({ length: 8 }, (_, i) => (t as any).cameraEntity?.cameraData?.values.statLevels.values[i] ?? -1),
                maxHp: Math.round(t.healthData.values.maxHealth), bodyDmg: Math.round((t as any).damagePerTick * 100) / 100,
                dmgTaken: s >= 0 ? Object.fromEntries(Object.entries(inst.slots[s].player.damageTaken).map(([k, v]) => [k, Math.round(v)])) : null,
                level: (t as any).cameraEntity?.cameraData?.values.level ?? -1,
                hp: s >= 0 ? Math.round(inst.slots[s].player.healthFrac() * 100) / 100 : 1,
                barrels: t.barrels.map(b => [r1(b.positionData.values.x), r1(b.positionData.values.y),
                    Math.round(b.positionData.values.angle * 100) / 100, r1(b.physicsData.values.size), r1(b.physicsData.values.width)]),
            };
        });
        const proj = world.projectiles.map(p => {
            let o: any = p.relationsData.values.owner;
            while (o && !TankBody.isTank(o) && o.relationsData?.values.owner && o.relationsData.values.owner !== o) o = o.relationsData.values.owner;
            return [r1(p.positionData.values.x), r1(p.positionData.values.y), r1(p.physicsData.values.size), side(o)];
        });
        const shapes = world.shapes.map(sh => [r1(sh.positionData.values.x), r1(sh.positionData.values.y), r1(sh.physicsData.values.size),
            sh.physicsData.values.sides, Math.round(sh.positionData.values.angle * 100) / 100]);
        return { tick: inst.game.tick - inst.startTick, arena: inst.game.arena.arenaData.values.rightX, tanks, proj, shapes };
    }

    /** Final frame of each game's last finished episode (only kept when cfg.keep_final_render, for videos). */
    public finalRender: (ReturnType<HeadlessEnv["renderState"]> | null)[] = [];

    /** Live config change (e.g. curriculum). Applies to episodes that start after this call. */
    private applyMask() {
        maskedClassIds.clear();
        for (const t of this.cfg.mask_class_ids ?? []) maskedClassIds.add(t);
    }

    public updateConfig(patch: Partial<EnvConfig>) {
        this.cfg = { ...this.cfg, ...patch, reward: { ...this.cfg.reward, ...(patch.reward ?? {}) } };
        this.applyMask();
    }

    public resetAll() {
        for (const g of this.games) g.game.dispose();
        this.games = [];
        for (let i = 0; i < this.cfg.num_games; ++i) this.games.push(this.newGame());
        this.reward.fill(0); this.done.fill(0); this.info.fill(0);
        this.writeAllObs();
    }

    /** actions: int32 [numSlots * 3] = (move 0..8, aim 0..n_aim-1, fire 0/1). Ignored for scripted slots. */
    public step(actions: Int32Array) {
        const cfg = this.cfg, S = cfg.slots_per_game;
        this.reward.fill(0); this.done.fill(0); this.info.fill(0);

        for (let gi = 0; gi < this.games.length; ++gi) {
            const inst = this.games[gi];
            const game = inst.game;
            const world = inst.world ?? snapshotWorld(game);

            // 1) queue this step's decisions
            for (let s = 0; s < S; ++s) {
                const slot = inst.slots[s];
                if (!slot.player.isAlive()) continue;
                const at = game.tick + 1 + slot.delay;
                if (slot.controller === Controller.Policy) {
                    const base = (gi * S + s) * 3;
                    const mv = clampInt(actions[base], 0, 8), aim = clampInt(actions[base + 1], 0, cfg.n_aim - 1);
                    const fire = clampInt(actions[base + 2], 0, (cfg.n_fire ?? 2) - 1);
                    const angle = aimAngle(!!cfg.aim_relative, aim, cfg.n_aim,
                        cfg.aim_relative ? nearestEnemyAngle(world, slot.player) : null, Math.atan2(slot.lastAimSin, slot.lastAimCos));
                    slot.queue.push({ at, mx: MOVE_DIRS[mv][0], my: MOVE_DIRS[mv][1], angle, aimX: 0, aimY: 0, world: false, fire });
                    slot.lastMove = mv; slot.lastAimCos = Math.cos(angle); slot.lastAimSin = Math.sin(angle); slot.lastFire = fire;
                } else if (slot.brain) {
                    const d = slot.brain.decide(game, world, slot.player, cfg.frame_skip);
                    slot.queue.push({ at, mx: d.mx, my: d.my, angle: 0, aimX: d.aimX, aimY: d.aimY, world: true, fire: d.fire });
                }
            }

            // 2) advance frame_skip ticks, applying whatever action has "arrived" at the server
            for (let k = 0; k < cfg.frame_skip; ++k) {
                game.step(() => {
                    for (const slot of inst.slots) {
                        if (slot.ext && slot.player.isAlive()) {
                            const view = captureFor(game, slot.player, game.tick - inst.startTick);
                            const d = toInputs(view, slot.ext(view.frame));
                            slot.cur = { at: game.tick, mx: d.mx, my: d.my, angle: 0, aimX: d.aimX, aimY: d.aimY, world: true, fire: d.fire } as any;
                        }
                        while (slot.queue.length && slot.queue[0].at <= game.tick) slot.cur = slot.queue.shift()!;
                        const a = slot.cur;
                        const p = slot.player;
                        if (!a || !p.isAlive()) continue;
                        const t = p.tank!;
                        const x = t.positionData.values.x, y = t.positionData.values.y;
                        const ax = a.world ? a.aimX : x + Math.cos(a.angle) * 400;
                        const ay = a.world ? a.aimY : y + Math.sin(a.angle) * 400;
                        p.applyInputs(a.mx, a.my, ax, ay, a.fire);
                    }
                });
            }
            for (const slot of inst.slots) slot.player.progress();
            inst.world = snapshotWorld(game);

            // 3) rewards, terminations, resets
            const gameOver = game.tick - inst.startTick >= cfg.max_game_ticks;
            if (cfg.mode === "duel") this.evalDuel(gi, inst, gameOver);
            else this.evalFFA(gi, inst, gameOver);
        }

        this.writeAllObs();
    }

    // ------------------------------------------------------------------ rewards

    private evalDuel(gi: number, inst: GameInstance, timeout: boolean) {
        const r = this.cfg.reward;
        const [a, b] = inst.slots;
        if (inst.handicap > 0 && !inst.handicapApplied) {  // finishing practice: knock the bot down, without paying the agent for it
            inst.handicapApplied = true;
            const t = b.player.tank;
            if (t && b.player.isAlive()) t.healthData.health = Math.max(1, t.healthData.values.maxHealth * inst.handicap);
            a.prevOppHp = b.player.healthFrac(); b.prevHp = b.player.healthFrac();
        }
        const alive = [a.player.isAlive(), b.player.isAlive()];
        const hp = [a.player.healthFrac(), b.player.healthFrac()];
        const over = timeout || !alive[0] || !alive[1];
        // potential-based shaping: Phi = -approach * dist/1000, reward = Phi' - Phi (only while both are alive)
        const dist = alive[0] && alive[1] ? duelDistance(inst) : inst.prevDist;
        const far = r.range_far ?? 0;
        const phi = (d: number) => -Math.max(0, d - far) / 1000;
        const shaping = r.approach * (phi(dist) - phi(inst.prevDist));
        inst.prevDist = dist;
        for (let s = 0; s < 2; ++s) {
            const me = inst.slots[s], o = 1 - s;
            const idx = gi * 2 + s;
            const dOpp = me.prevOppHp - hp[o], dMe = me.prevHp - hp[s];
            let rew = r.hp_net ? r.damage_dealt * dOpp - r.damage_taken * dMe
                               : r.damage_dealt * Math.max(0, dOpp) - r.damage_taken * Math.max(0, dMe);
            rew += shaping;
            const ramBot = inst.slots[o].controller === Controller.Scripted && !inst.slots[o].ext
                && (this.cfg.ram_tank_ids ?? []).includes(me.oppTank);
            if (r.range_cost && alive[0] && alive[1] && !(r.range_cost_skip_ram && ramBot))
                rew -= r.range_cost * Math.max(0, dist - far) / 1000 * this.cfg.frame_skip / 25;
            if (r.dodge && me.controller === Controller.Policy && alive[0] && alive[1]) rew += this.dodgeReward(inst.world ?? snapshotWorld(inst.game), me, r);
            if (r.ram_near_cost && ramBot && alive[0] && alive[1])
                rew -= r.ram_near_cost * Math.max(0, (r.ram_near ?? 800) - dist) / 100 * this.cfg.frame_skip / 25;
            if (r.aim_boost && me.lastFire && alive[0] && alive[1] && dist < 2000) {
                const mt = me.player.tank!.positionData.values, ot = inst.slots[o].player.tank!.positionData.values;
                const dx = ot.x - mt.x, dy = ot.y - mt.y, n = Math.hypot(dx, dy) || 1;
                const c = (me.lastAimCos * dx + me.lastAimSin * dy) / n;
                if (c > 0.5) rew += r.aim_boost * c;
            }
            if (r.collision) {
                const ram = me.player.damageTaken.ram;
                const maxHp = Math.max(1, me.player.tank?.healthData.values.maxHealth ?? me.prevMaxHp);
                if (me.player.tank) me.prevMaxHp = maxHp;
                rew -= r.collision * Math.max(0, ram - me.prevRam) / maxHp;
                me.prevRam = ram;
            }
            me.prevHp = hp[s]; me.prevOppHp = hp[o];
            if (over) {
                const outcome = alive[s] && !alive[o] ? 1 : !alive[s] && alive[o] ? -1 : 0;
                const oppSlot = inst.slots[o];
                const vsRammer = !!r.draw_vs_ram_hp && oppSlot.controller === Controller.Scripted
                    && (this.cfg.ram_tank_ids ?? []).includes(me.oppTank);
                rew += outcome > 0 ? r.win : outcome < 0 ? r.loss : r.draw;
                if (outcome === 0 && vsRammer) rew -= (r.collision ?? 0) * Math.max(0, hp[s]);
                if (outcome === 0 && r.draw_hp) rew -= r.draw_hp * Math.max(0, hp[s]);
                this.done[idx] = 1;
                this.writeInfo(idx, outcome, me, inst);
            }
            this.reward[idx] = rew;
        }
        if (over) {
            if ((this.cfg as any).keep_final_render) this.finalRender[gi] = this.renderState(gi);
            inst.game.dispose();
            this.games[gi] = this.newGame();
        }
    }

    /** Dodge reward for one slot this step (see RewardConfig.dodge). */
    private dodgeReward(world: WorldSnapshot, me: Slot, r: RewardConfig): number {
        const t = me.player.tank;
        if (!t) return 0;
        const team = t.relationsData.values.team;
        const px = t.positionData.values.x, py = t.positionData.values.y, vx = t.velocity.x, vy = t.velocity.y;
        const mySize = t.physicsData.values.size;
        const taken = me.player.damageTaken.bullet;
        const horizon = r.dodge_ticks ?? 15;
        const seen = new Set<object>();
        let dodged = 0;
        for (const p of world.projectiles) {
            if (p.relationsData.values.team === team || p instanceof Drone || p instanceof Trap) continue;
            seen.add(p);
            const dx = p.positionData.values.x - px, dy = p.positionData.values.y - py;
            const rvx = p.velocity.x - vx, rvy = p.velocity.y - vy;
            const touch = mySize + p.physicsData.values.size;
            const before = me.threats.get(p);
            if (before !== undefined) {
                if (Math.hypot(dx, dy) < touch || taken > before) me.threats.delete(p);      // touched us, or we got hit meanwhile
                else if (dx * rvx + dy * rvy > 0) { me.threats.delete(p); dodged += 1; }   // moving away: it went past
                continue;
            }
            const vv = rvx * rvx + rvy * rvy;
            if (vv < 1e-6) continue;
            const tca = -(dx * rvx + dy * rvy) / vv;
            if (tca <= 0 || tca > horizon) continue;
            if (Math.hypot(dx + rvx * tca, dy + rvy * tca) < touch) me.threats.set(p, taken);  // on course to hit us
        }
        for (const p of [...me.threats.keys()]) if (!seen.has(p)) me.threats.delete(p);     // gone: no credit
        if (!dodged) return 0;
        const pay = Math.min(dodged * (r.dodge ?? 0), Math.max(0, (r.dodge_cap ?? Infinity) - me.dodgePaid));
        me.dodgePaid += pay;
        return pay;
    }

    private evalFFA(gi: number, inst: GameInstance, timeout: boolean) {
        const r = this.cfg.reward, S = this.cfg.slots_per_game;
        for (let s = 0; s < S; ++s) {
            const me = inst.slots[s];
            const idx = gi * S + s;
            const p = me.player;
            const alive = p.isAlive();
            const hp = p.healthFrac();
            const score = p.score;
            let rew = r.score * (Math.log1p(Math.max(0, score)) - Math.log1p(Math.max(0, me.prevScore)))
                    - r.damage_taken * Math.max(0, me.prevHp - hp)
                    + r.kill * (p.kills - me.prevKills);
            me.prevHp = hp; me.prevScore = score; me.prevKills = p.kills;
            if (!alive) rew += r.death;
            if (!alive || timeout) {
                this.done[idx] = 1;
                this.writeInfo(idx, alive ? 0 : -1, me, inst);
                if (!timeout) { inst.slots[s] = this.newSlot(inst.game, s, inst.slots); inst.world = undefined; } // respawn: new tank, re-snapshot
            }
            this.reward[idx] = rew;
        }
        if (timeout) {
            inst.game.dispose();
            this.games[gi] = this.newGame();
        }
    }

    /** Duel shot counter: each front-gun bullet is filed under the distance it was fired from, and counted as a hit
     *  the first time it damages the opposing tank's body (bullets, drones and shapes don't count). */
    private shotTrack = new WeakMap<object, { slot: Slot; bin: number; target: object; hit: boolean }>();
    private installShotHooks() {
        if (this.cfg.mode !== "duel") return;
        ShotHooks.fire = (b: any) => {
            if (!b.barrelEntity || b.barrelEntity.definition?.angle !== 0) return;
            for (const inst of this.games) {
                if (!inst) continue;
                for (let s = 0; s < inst.slots.length; ++s) {
                    const sl = inst.slots[s];
                    if (sl.player.tank !== b.tank) continue;
                    const target = inst.slots[1 - s]?.player.tank;
                    if (!target) return;
                    const d = duelDistance(inst);
                    let bin = 0; while (bin < SHOT_BINS.length && d >= SHOT_BINS[bin]) ++bin;
                    sl.shots[2 * bin] += 1;
                    this.shotTrack.set(b, { slot: sl, bin, target, hit: false });
                    return;
                }
            }
        };
        ShotHooks.hit = (a: any, t: any) => {
            const r = this.shotTrack.get(a);
            if (!r || r.hit || t !== r.target) return;
            r.hit = true;
            r.slot.shots[2 * r.bin + 1] += 1;
        };
    }

    private writeInfo(idx: number, outcome: number, slot: Slot, inst: GameInstance) {
        const o = idx * INFO_DIM;
        this.info[o] = outcome;
        this.info[o + 1] = slot.player.score;
        this.info[o + 2] = slot.player.level;
        this.info[o + 3] = slot.player.kills;
        this.info[o + 4] = slot.oppTank;
        this.info[o + 5] = inst.game.tick - slot.epStartTick;
        this.info[o + 6] = slot.player.contacts;
        this.info[o + 7] = slot.player.contactsInitiated;
        const other = this.cfg.mode === "duel" ? inst.slots.find(s => s !== slot) : undefined;
        this.info[o + 8] = other ? other.player.damageTaken.ram : 0;
        this.info[o + 9] = slot.player.damageTaken.ram;
        this.info[o + 11] = other ? other.player.damageTaken.bullet : 0;
        this.info[o + 12] = slot.player.damageTaken.bullet;
        this.info[o + 13] = inst.handicap;
        for (let k = 0; k < 10; ++k) this.info[o + 14 + k] = slot.shots[k];
        const ob = other?.brain;
        this.info[o + 24] = ob && ob.archetype !== "rammer" && ob.archetype !== "thruster"
            ? (ob.style === "aggressive" ? 1 : ob.style === "balanced" ? 2 : 3) : 0;
        this.info[o + 25] = ob && ob.archetype === "drone" ? (ob.screens ? 2 : 1) : 0;
        this.info[o + 26] = other && other.brain ? other.build : 0;
    }

    // ------------------------------------------------------------------ construction

    private samplePhysics(): PhysicsParams {
        const p = defaultPhysicsParams();
        for (const k of PHYSICS_KEYS) {
            const range = (this.cfg.dr_ranges[k] ?? 0) * this.cfg.dr_scale;
            p[k] = 1 + range * (2 * Math.random() - 1);
        }
        return p;
    }

    private newGame(): GameInstance {
        const cfg = this.cfg;
        const size = Math.round(randRange(cfg.arena_size));
        const shapes = randInt(cfg.shapes);
        const game = new GameServer(makeArenaClass(size, shapes), "headless");
        game.physics = this.samplePhysics();
        const inst: GameInstance = { game, slots: [], startTick: game.tick, prevDist: 0, handicap: 0, handicapApplied: false };
        for (let s = 0; s < cfg.slots_per_game; ++s) inst.slots.push(this.newSlot(game, s, inst.slots));
        if (cfg.mode === "duel") {
            inst.slots[0].oppTank = inst.slots[1].player.tank!.currentTank;
            inst.slots[1].oppTank = inst.slots[0].player.tank!.currentTank;
            // rammer bots: re-place them using close_start_ram (the class is only known after spawning)
            const cr = cfg.close_start_ram, ramOpp = inst.slots[1];
            if (cr && ramOpp.controller === Controller.Scripted && !ramOpp.ext && (cfg.ram_tank_ids ?? []).includes(inst.slots[0].oppTank)) {
                const range: [number, number] = Math.random() < cr[0] ? [cr[1], cr[2]]
                    : [Math.max(cr[1], cfg.spawn_dist[0]), Math.max(cr[1], cfg.spawn_dist[1])];
                const [x, y] = this.spawnPoint(game, 1, [inst.slots[0]], range);
                const t = ramOpp.player.tank!;
                t.positionData.x = x; t.positionData.y = y;
            }
            if (inst.slots[1].ext) {
                inst.slots[0].oppTank = RIVAL_ID;
                const hp = cfg.external?.hp ?? 1;
                if (hp < 1) inst.handicap = Math.max(0.05, hp);
            }
            for (let s = 0; s < 2; ++s) inst.slots[s].prevOppHp = inst.slots[1 - s].player.healthFrac();
            inst.prevDist = duelDistance(inst);
            const opp = inst.slots[1];
            const p = opp.controller === Controller.Scripted && !opp.ext ? (cfg.handicap_by_tank?.[String(inst.slots[0].oppTank)] ?? 0) : 0;
            if (p > 0 && Math.random() < p && !opp.ext) inst.handicap = randRange(cfg.handicap_hp ?? [0.2, 0.6]);
        }
        return inst;
    }

    private spawnPoint(game: GameServer, s: number, others: Slot[], rangeOverride?: [number, number]): [number, number] {
        const a = game.arena.arenaData.values, margin = 300;
        const clampX = (x: number) => Math.max(a.leftX + margin, Math.min(a.rightX - margin, x));
        const clampY = (y: number) => Math.max(a.topY + margin, Math.min(a.bottomY - margin, y));
        if (this.cfg.mode === "duel" && s === 1 && others[0]?.player.tank) {
            const t = others[0].player.tank;
            const x0 = t.positionData.values.x, y0 = t.positionData.values.y;
            const cs = this.cfg.close_start;
            const range: [number, number] = rangeOverride ?? (cs && Math.random() < cs[0] ? [cs[1], cs[2]] : this.cfg.spawn_dist);
            for (let i = 0; i < 20; ++i) {
                const d = randRange(range), ang = Math.random() * Math.PI * 2;
                const x = clampX(x0 + Math.cos(ang) * d), y = clampY(y0 + Math.sin(ang) * d);
                if (Math.hypot(x - x0, y - y0) >= range[0] * 0.8) return [x, y];
            }
            return [clampX(-x0), clampY(-y0)];
        }
        if (this.cfg.mode === "duel") {
            return [clampX(randRange([a.leftX, a.rightX])), clampY(randRange([a.topY, a.bottomY]))];
        }
        // FFA: like the engine's findPlayerSpawnLocation (prefer the outer ring, >=1000 from other tanks),
        // but usable outside a tick (the engine version needs the collision grid).
        const tanks = others.filter(o => o.player.isAlive()).map(o => o.player.tank!.positionData.values);
        let best: [number, number] = [0, 0], bestD = -1;
        for (let i = 0; i < 30; ++i) {
            const x = clampX(randRange([a.leftX, a.rightX])), y = clampY(randRange([a.topY, a.bottomY]));
            if (i < 20 && Math.max(Math.abs(x), Math.abs(y)) < a.rightX / 2) continue;
            const d = tanks.reduce((m, t) => Math.min(m, Math.hypot(t.x - x, t.y - y)), Infinity);
            if (d >= 1000) return [x, y];
            if (d > bestD) { bestD = d; best = [x, y]; }
        }
        return best;
    }

    private newSlot(game: GameServer, s: number, others: Slot[]): Slot {
        const cfg = this.cfg;
        const isLearner = s < cfg.learner_slots;
        const controller = isLearner || Math.random() >= cfg.p_scripted ? Controller.Policy : Controller.Scripted;
        const player = new HeadlessPlayer(game);
        const [x, y] = this.spawnPoint(game, s, others);
        let brain: BotBrain | null = null;
        let ext: ExternalAgent | null = null;
        let botBuild = 0;

        if (controller === Controller.Policy) {
            const level = randInt(isLearner ? cfg.start_level : cfg.opponent_start_level);
            player.spawn({ level, path: cfg.agent_path, build: this.agentBuild, priority: this.agentPriority, x, y, name: "agent" });
        } else if (cfg.external && External.create && Math.random() < (cfg.external.frac ?? 1)) {
            const X = cfg.external;
            player.spawn({ level: randInt(cfg.opponent_start_level), path: upgradePathTo(X.tank), build: parseBuild(X.build),
                           priority: defaultPriorityFor(X.tank), x, y, name: X.name ?? "external" });
            const ad = game.arena.arenaData.values;
            ext = External.create(Math.round(ad.rightX - ad.leftX));
        } else {
            const level = randInt(cfg.opponent_start_level);
            const pool = cfg.mode === "duel" ? cfg.opponent_tanks : tanksAvailableAt(level, cfg.opponent_tanks);
            let tankId: number;
            const W = cfg.mode === "duel" ? cfg.opponent_weights : undefined;
            if (W) {
                const ws = pool.map(t => Math.max(0, W[String(t)] ?? 1));
                let u = Math.random() * ws.reduce((a, b) => a + b, 0);
                tankId = pool[pool.length - 1];
                for (let k = 0; k < pool.length; ++k) { if ((u -= ws[k]) <= 0) { tankId = pool[k]; break; } }
            } else tankId = pick(pool);
            const fast = Math.random() < (cfg.fast_build_by_tank?.[String(tankId)] ?? cfg.fast_build_frac ?? 0);
            botBuild = defaultBuildFor(tankId, fast) === defaultBuildFor(tankId, !fast) ? 0 : fast ? 2 : 1;
            player.spawn({ level, path: upgradePathTo(tankId), build: parseBuild(defaultBuildFor(tankId, fast)),
                           priority: defaultPriorityFor(tankId), x, y, name: "bot" });
            const hi = cfg.bot_skill_by_tank?.[String(tankId)];
            brain = BotBrain.random(tankId, hi === undefined ? randRange(cfg.bot_skill) : randRange([Math.max(0, hi - 0.3), hi]),
                                    { style: cfg.bot_style, screens: cfg.bot_screens });
        }

        return {
            player, controller, brain, ext,
            delay: randInt(cfg.latency_ticks),
            noise: { posSigma: Math.random() * cfg.obs_noise, dropProb: Math.random() * cfg.obs_drop, classDrop: cfg.class_dropout ?? 0 } as any,
            queue: [], cur: null,
            lastMove: 0, lastAimCos: 1, lastAimSin: 0, lastFire: 0,
            epStartTick: game.tick,
            prevHp: player.healthFrac(), prevOppHp: 1, prevScore: player.score, prevKills: 0, prevRam: 0, prevMaxHp: 1,
            oppTank: -1,
            build: botBuild,
            shots: new Array(10).fill(0),
            threats: new Map(), dodgePaid: 0,
        };
    }

    private writeAllObs() {
        const S = this.cfg.slots_per_game;
        for (let gi = 0; gi < this.games.length; ++gi) {
            const inst = this.games[gi];
            const world: WorldSnapshot = inst.world ?? (inst.world = snapshotWorld(inst.game));
            const timeLeft = 1 - (inst.game.tick - inst.startTick) / this.cfg.max_game_ticks;
            for (let s = 0; s < S; ++s) {
                const slot = inst.slots[s];
                const idx = gi * S + s;
                this.controller[idx] = slot.controller;
                this.info[idx * INFO_DIM + 10] = slot.oppTank;
                writeObservation(inst.game, world, slot.player, slot.noise, {
                    lastMove: slot.lastMove, lastAimCos: slot.lastAimCos, lastAimSin: slot.lastAimSin,
                    lastFire: slot.lastFire, timeLeftFrac: timeLeft,
                }, this.obs, idx * OBS_DIM);
            }
        }
    }
}

function clampInt(v: number, lo: number, hi: number) {
    v = v | 0;
    return v < lo ? lo : v > hi ? hi : v;
}
