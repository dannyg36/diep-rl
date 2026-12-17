/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    Egocentric, screen-limited observation vector. Layout is reported to Python on INIT,
    so keep `OBS_LAYOUT` in sync with what `writeObservation` writes.
*/

import type GameServer from "../Game";
import ObjectEntity from "../Entity/Object";
import TankBody from "../Entity/Tank/TankBody";
import AbstractShape from "../Entity/Shape/AbstractShape";
import Bullet from "../Entity/Tank/Projectile/Bullet";
import Drone from "../Entity/Tank/Projectile/Drone";
import Trap from "../Entity/Tank/Projectile/Trap";
import Skimmer from "../Entity/Tank/Projectile/Skimmer";
import CrocSkimmer from "../Entity/Tank/Projectile/CrocSkimmer";
import Rocket from "../Entity/Tank/Projectile/Rocket";
import Minion from "../Entity/Tank/Projectile/Minion";

/** Projectiles that fire bullets of their own: Skimmer / Croc missiles (spray sideways as they spin),
 *  Rocketeer rockets, Factory minions. */
const firesBullets = (p: object) => p instanceof Skimmer || p instanceof CrocSkimmer || p instanceof Rocket || p instanceof Minion;
import { Entity } from "../Native/Entity";
import { NUM_TANK_IDS, TANK_DESC_DIM, tankDescriptor } from "./Tanks";
import type { HeadlessPlayer } from "./Player";

export const K_TANKS = 8;
export const K_PROJ = 32;
export const K_SHAPES = 16;

/** Last action fed back to the policy: move (9 one-hot), aim (cos, sin), fire left, fire right. */
export const LAST_ACTION_DIM = 13;
/** Reload progress of the left- and right-trigger cannons (0 = just fired, 1 = loaded). */
export const CANNON_DIM = 2;
export const SELF_DIM = 19 + 8 + NUM_TANK_IDS + LAST_ACTION_DIM + CANNON_DIM;
export const TANK_DIM = 17 + NUM_TANK_IDS + TANK_DESC_DIM; // class descriptor appended last (obs version 2)

/** Classes whose identity is never shown (held-out opponents): the agent only sees their descriptor. */
export const maskedClassIds = new Set<number>();
export const PROJ_DIM = 17;
export const SHAPE_DIM = 16;

export const OBS_LAYOUT = {
    self: SELF_DIM,
    tanks: [K_TANKS, TANK_DIM],
    proj: [K_PROJ, PROJ_DIM],
    shapes: [K_SHAPES, SHAPE_DIM],
};
export const OBS_DIM = SELF_DIM + K_TANKS * TANK_DIM + K_PROJ * PROJ_DIM + K_SHAPES * SHAPE_DIM;

const POS = 1000;   // position scale (diep units)
const VEL = 30;     // velocity scale (units / tick)

const SHAPE_TYPES = ["square", "triangle", "pentagon", "alphaPentagon", "crasher"];

/** Everything worth observing in a game, gathered once per step and shared by all slots. */
export interface WorldSnapshot {
    tanks: TankBody[];
    projectiles: Bullet[];
    shapes: AbstractShape[];
}

export function snapshotWorld(game: GameServer): WorldSnapshot {
    const out: WorldSnapshot = { tanks: [], projectiles: [], shapes: [] };
    const inner = game.entities.inner;
    for (let id = 0; id <= game.entities.lastId; ++id) {
        const e = inner[id];
        if (!e || e.hash === 0 || !ObjectEntity.isObject(e)) continue;
        if (e.deletionAnimation) continue;
        if (TankBody.isTank(e)) out.tanks.push(e);
        else if (e instanceof Bullet) out.projectiles.push(e);
        else if (e instanceof AbstractShape) out.shapes.push(e);
    }
    return out;
}

/** Noise settings for one slot's episode (sampled by the env). */
export interface ObsNoise {
    posSigma: number;
    dropProb: number;
}

const gauss = () => {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};

const clip = (x: number, lo = -5, hi = 5) => (x < lo ? lo : x > hi ? hi : x);

/**
 * Reload progress of the cannons on one trigger: 0 right after a shot, 1 when the next shot can go out.
 * Barrels without a trigger count as left; drawn-only barrels ("none") are skipped; 0 if there are none.
 */
function cannonReady(tank: TankBody, trigger: "left" | "right"): number {
    let best = -1;
    for (const b of tank.barrels) {
        const t = (b.definition as any).trigger ?? "left";
        if (t !== trigger) continue;
        const full = b.shootCycle.reloadTime * (1 + b.definition.delay);
        best = Math.max(best, full > 0 ? Math.min(1, b.shootCycle.pos / full) : 1);
    }
    return best < 0 ? 0 : best;
}

export interface SelfExtras {
    lastMove: number;
    lastAimCos: number;
    lastAimSin: number;
    /** Fire buttons held last step, as a bit mask: 1 = left, 2 = right. */
    lastFire: number;
    timeLeftFrac: number;
}

/** Visible half-extents of a 16:9 screen at this camera FOV (matches Client.ts input clamping). */
export function viewHalfExtents(player: HeadlessPlayer): [number, number] {
    const fov = player.camera && Entity.exists(player.camera) ? player.camera.cameraData.values.FOV : 0.4;
    return [960 / fov, 540 / fov];
}

/**
 * Writes the observation for `player` into `out` at `off`. Returns the number of enemy tanks in view.
 * A dead player gets an all-zero observation.
 */
export function writeObservation(game: GameServer, world: WorldSnapshot, player: HeadlessPlayer,
                                 noise: ObsNoise, extras: SelfExtras, out: Float32Array, off: number): number {
    out.fill(0, off, off + OBS_DIM);
    const tank = player.tank;
    if (!tank || !player.isAlive()) return 0;

    const px = tank.positionData.values.x, py = tank.positionData.values.y;
    const pvx = tank.velocity.x, pvy = tank.velocity.y;
    const team = tank.relationsData.values.team;
    const [hw, hh] = viewHalfExtents(player);
    const arena = game.arena.arenaData.values;
    const camera = player.camera!;

    const inView = (e: ObjectEntity) => {
        const s = e.physicsData.values.size;
        return Math.abs(e.positionData.values.x - px) < hw + s && Math.abs(e.positionData.values.y - py) < hh + s;
    };
    const keep = () => noise.dropProb <= 0 || Math.random() >= noise.dropProb;
    const nx = () => noise.posSigma > 0 ? gauss() * noise.posSigma : 0;

    // ---- enemy tanks
    const tanks: [number, TankBody][] = [];
    for (const t of world.tanks) {
        if (t === tank || t.relationsData.values.team === team) continue;
        if (t.styleData.values.opacity <= 0) continue; // invisible tanks are not sent to real clients either
        if (!inView(t) || !keep()) continue;
        const dx = t.positionData.values.x - px, dy = t.positionData.values.y - py;
        tanks.push([dx * dx + dy * dy, t]);
    }
    tanks.sort((a, b) => a[0] - b[0]);

    // ---- self
    let o = off;
    const hp = tank.healthData.values;
    out[o++] = hp.health / Math.max(1, hp.maxHealth);
    out[o++] = hp.maxHealth / 500;
    out[o++] = pvx / VEL;
    out[o++] = pvy / VEL;
    out[o++] = camera.cameraData.values.level / 45;
    out[o++] = Math.log1p(Math.max(0, tank.scoreData.values.score)) / 12;
    out[o++] = px / Math.max(1, arena.rightX);
    out[o++] = py / Math.max(1, arena.bottomY);
    out[o++] = clip((px - arena.leftX) / 2000, 0, 1);
    out[o++] = clip((arena.rightX - px) / 2000, 0, 1);
    out[o++] = clip((py - arena.topY) / 2000, 0, 1);
    out[o++] = clip((arena.bottomY - py) / 2000, 0, 1);
    out[o++] = hw / 3000;
    out[o++] = tank.physicsData.values.size / 100;
    out[o++] = tank.damageReduction === 0 ? 1 : 0; // spawn protection
    out[o++] = camera.cameraData.values.movementSpeed;
    out[o++] = tank.reloadTime / 15;
    out[o++] = extras.timeLeftFrac;
    out[o++] = Math.min(tanks.length, K_TANKS) / K_TANKS;
    const levels = camera.cameraData.values.statLevels.values;
    for (let i = 0; i < 8; ++i) out[o++] = levels[i] / 7;
    const tid = tank.currentTank;
    if (tid >= 0 && tid < NUM_TANK_IDS) out[o + tid] = 1;
    o += NUM_TANK_IDS;
    if (extras.lastMove >= 0 && extras.lastMove < 9) out[o + extras.lastMove] = 1;
    o += 9;
    out[o++] = extras.lastAimCos;
    out[o++] = extras.lastAimSin;
    out[o++] = extras.lastFire & 1 ? 1 : 0;         // left trigger held last step
    out[o++] = extras.lastFire & 2 ? 1 : 0;         // right trigger held last step
    out[o++] = cannonReady(tank, "left");
    out[o++] = cannonReady(tank, "right");

    // ---- tanks
    o = off + SELF_DIM;
    for (let k = 0; k < Math.min(K_TANKS, tanks.length); ++k) {
        const t = tanks[k][1];
        const b = o + k * TANK_DIM;
        const dx = t.positionData.values.x - px + nx(), dy = t.positionData.values.y - py + nx();
        const th = t.healthData.values;
        out[b] = 1;
        out[b + 1] = dx / POS;
        out[b + 2] = dy / POS;
        out[b + 3] = Math.sqrt(dx * dx + dy * dy) / POS;
        out[b + 4] = clip((t.velocity.x - pvx) / VEL);
        out[b + 5] = clip((t.velocity.y - pvy) / VEL);
        out[b + 6] = clip(t.velocity.x / VEL);
        out[b + 7] = clip(t.velocity.y / VEL);
        out[b + 8] = th.health / Math.max(1, th.maxHealth);
        out[b + 9] = th.maxHealth / 500;
        out[b + 10] = t.physicsData.values.size / 100;
        out[b + 11] = Math.cos(t.positionData.values.angle);
        out[b + 12] = Math.sin(t.positionData.values.angle);
        out[b + 13] = (t.cameraEntity && Entity.exists(t.cameraEntity) ? t.cameraEntity.cameraData.values.level : 45) / 45;
        out[b + 14] = t.styleData.values.opacity;
        out[b + 15] = t.damageReduction === 0 ? 1 : 0;
        out[b + 16] = Math.log1p(Math.max(0, t.scoreData.values.score)) / 12;
        const id = t.currentTank;
        const hideClass = maskedClassIds.has(id) || ((noise as any).classDrop ?? 0) > Math.random();
        if (id >= 0 && id < NUM_TANK_IDS && !hideClass) out[b + 17 + id] = 1;
        out.set(tankDescriptor(id), b + 17 + NUM_TANK_IDS);
    }

    // ---- enemy projectiles, nearest first
    const projs: [number, Bullet][] = [];
    for (const p of world.projectiles) {
        if (p.relationsData.values.team === team) continue;
        if (p.styleData.values.opacity <= 0) continue;
        if (!inView(p) || !keep()) continue;
        const dx = p.positionData.values.x - px, dy = p.positionData.values.y - py;
        // projectiles that fire their own bullets count as half as far away, so a missile's spray can't push
        // the missile itself out of the K_PROJ nearest
        projs.push([(dx * dx + dy * dy) * (firesBullets(p) ? 0.25 : 1), p]);
    }
    projs.sort((a, b) => a[0] - b[0]);
    o = off + SELF_DIM + K_TANKS * TANK_DIM;
    const mySize = tank.physicsData.values.size;
    for (let k = 0; k < Math.min(K_PROJ, projs.length); ++k) {
        const p = projs[k][1];
        const b = o + k * PROJ_DIM;
        const dx = p.positionData.values.x - px + nx(), dy = p.positionData.values.y - py + nx();
        const rvx = p.velocity.x - pvx, rvy = p.velocity.y - pvy;
        // time of closest approach (ticks) and miss distance, relative to our current motion
        const vv = rvx * rvx + rvy * rvy;
        let tca = vv > 1e-6 ? -(dx * rvx + dy * rvy) / vv : 0;
        if (tca < 0) tca = 0;
        const mx = dx + rvx * tca, my = dy + rvy * tca;
        const miss = Math.sqrt(mx * mx + my * my) - mySize - p.physicsData.values.size;
        out[b] = 1;
        out[b + 1] = dx / POS;
        out[b + 2] = dy / POS;
        out[b + 3] = Math.sqrt(dx * dx + dy * dy) / POS;
        out[b + 4] = clip(rvx / VEL);
        out[b + 5] = clip(rvy / VEL);
        out[b + 6] = clip(p.velocity.x / VEL);
        out[b + 7] = clip(p.velocity.y / VEL);
        out[b + 8] = p.physicsData.values.size / 50;
        out[b + 9] = p.healthData.values.health / 50;
        out[b + 10] = (p as any).damagePerTick / 50;
        const isDrone = p instanceof Drone, isTrap = p instanceof Trap;
        out[b + 11] = !isDrone && !isTrap ? 1 : 0;
        out[b + 12] = isDrone ? 1 : 0;
        out[b + 13] = isTrap ? 1 : 0;
        out[b + 14] = firesBullets(p) ? 1 : 0;   // this projectile will fire bullets of its own
        out[b + 15] = Math.min(tca, 75) / 75;
        out[b + 16] = clip(miss / POS);
    }

    // ---- shapes, nearest first
    const shapes: [number, AbstractShape][] = [];
    for (const s of world.shapes) {
        if (!inView(s) || !keep()) continue;
        const dx = s.positionData.values.x - px, dy = s.positionData.values.y - py;
        shapes.push([dx * dx + dy * dy, s]);
    }
    shapes.sort((a, b) => a[0] - b[0]);
    o = off + SELF_DIM + K_TANKS * TANK_DIM + K_PROJ * PROJ_DIM;
    for (let k = 0; k < Math.min(K_SHAPES, shapes.length); ++k) {
        const s = shapes[k][1];
        const b = o + k * SHAPE_DIM;
        const dx = s.positionData.values.x - px + nx(), dy = s.positionData.values.y - py + nx();
        const sh = s.healthData.values;
        out[b] = 1;
        out[b + 1] = dx / POS;
        out[b + 2] = dy / POS;
        out[b + 3] = Math.sqrt(dx * dx + dy * dy) / POS;
        out[b + 4] = clip((s.velocity.x - pvx) / VEL);
        out[b + 5] = clip((s.velocity.y - pvy) / VEL);
        out[b + 6] = s.physicsData.values.size / 100;
        out[b + 7] = sh.health / Math.max(1, sh.maxHealth);
        out[b + 8] = sh.maxHealth / 1000;
        const ti = SHAPE_TYPES.indexOf(s.arenaMobID ?? "");
        if (ti >= 0) out[b + 9 + ti] = 1;
        out[b + 14] = (s as any).damagePerTick / 50;
        out[b + 15] = Math.log1p(s.scoreReward) / 10;
    }

    return Math.min(tanks.length, K_TANKS);
}
